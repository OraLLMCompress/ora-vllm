"""Heterogeneous per-expert bucketed GGUF and single-launch multi-rate EXL3 MoE engine."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import torch
from humming.device import DeviceInfo

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.common import (
    MAX_ROUTE_EXPERTS,
    KernelSpec,
    _act_cpp_and_tag,
    _require,
    _require_disjoint_buffers,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.launch import (
    _launch_exl3_had128_in_unchecked,
    check_exl3_had128_in_args,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.multirate import (
    _launch_exl3_multirate_decode_unchecked,
    _launch_exl3_multirate_prefill_unchecked,
    canonical_exl3_format_tuple,
    check_exl3_multirate_decode_args,
    check_exl3_multirate_prefill_args,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.specs import _validate_aux_vec
from ora_vllm.kernels.exact_wire.kernels.gemm import (
    _launch_p1_decode_unchecked,
    _launch_prefill_bf16_unchecked,
    check_decode_args,
    check_prefill_args,
)
from ora_vllm.kernels.exact_wire.kernels.routing import (
    _launch_finalize_unchecked,
    _launch_route_unchecked,
    _launch_silu_mul_grouped_unchecked,
    check_finalize_args,
    check_route_args,
    check_silu_mul_grouped_args,
)
from ora_vllm.kernels.exact_wire.moe.bucket_plan import (
    BUCKET_PROJECTIONS,
    ExactWireBucketSpec,
    _plan_bucketed_schedule,
    _resolve_bucket_decode_knobs,
)
from ora_vllm.kernels.exact_wire.moe.schedule import (
    DEFAULT_BUCKETED_EXL3_DIRECT_MAX_M,
    DEFAULT_DIRECT_MAX_M,
    DEFAULT_PREFILL_MIN_M,
    ExactWireSchedule,
    max_pass_tokens,
)
from ora_vllm.kernels.exact_wire.moe.specs import moe_kernel_specs
from ora_vllm.kernels.exact_wire.moe.split_wire import (
    _guard_uva_load_state_dict,
    _has_uva_buffer,
    _refresh_split_wire_ptrs,
    _validate_and_build_split_wire,
)
from ora_vllm.kernels.exact_wire.moe.workspace import (
    Exl3ExactMoeWorkspace,
    GgufExactMoeWorkspace,
)
from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    ROWS,
    get_exact_wire_spec,
    prewarm_format_tables,
)


class ExactWireBucketedMoe(torch.nn.Module):
    """Mixed-format exact_wire MoE engine for heterogeneous EXL3 or GGUF layers.

    Uses ONE global compact route (``sm120_moe_route`` over all ``num_experts`` experts) and ONE
    shared ``y13`` ``(max_slots, 2 * inter)`` / ``y2`` ``(max_slots, hidden)`` workspace (reusing
    :class:`Exl3ExactMoeWorkspace` or :class:`GgufExactMoeWorkspace` verbatim).
    - **EXL3**: single-launch multi-rate dispatch via virtual-expert ``wire_ptrs`` and ``fmt_slots``
      tables (fusing ``gate_proj`` + ``up_proj`` and ``down_proj`` + finalize in 2 launches on
      direct decode).
    - **GGUF**: per-(projection, format) bucket launches using ``expert_remap`` and ``y_col_offset``
      to write directly into the left/right halves of ``y13`` with zero scatter/gather.
    """

    def __init__(
        self,
        *,
        family: Literal["exl3", "gguf"],
        gate_buckets: list[ExactWireBucketSpec],
        up_buckets: list[ExactWireBucketSpec],
        down_buckets: list[ExactWireBucketSpec],
        hidden: int,
        inter: int,
        num_experts: int,
        act_dtype: torch.dtype = torch.bfloat16,
        clamp_limit: float = 0.0,
        direct_max_m: int | None = None,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        pdl: bool = True,
    ) -> None:
        super().__init__()
        _require(family in ("exl3", "gguf"), f"unsupported bucket family {family!r}")
        _require(
            1 <= num_experts <= MAX_ROUTE_EXPERTS,
            f"num_experts={num_experts} out of [1, {MAX_ROUTE_EXPERTS}]",
        )
        _require(
            hidden > 0 and hidden % CHUNK_K == 0 and inter > 0 and inter % CHUNK_K == 0,
            f"exact_wire buckets require hidden, inter multiples of {CHUNK_K}, got ({hidden}, {inter})",
        )
        if family == "gguf":
            _require(act_dtype == torch.bfloat16, f"GGUF exact_wire buckets require bf16, got {act_dtype}")
            eff_direct_max_m = DEFAULT_DIRECT_MAX_M if direct_max_m is None else int(direct_max_m)
        else:
            _act_cpp_and_tag(act_dtype)
            eff_direct_max_m = (
                DEFAULT_BUCKETED_EXL3_DIRECT_MAX_M
                if direct_max_m is None
                else int(direct_max_m)
            )

        self.family: Literal["exl3", "gguf"] = family
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.num_experts = int(num_experts)
        self.act_dtype = act_dtype
        self.clamp_limit = float(clamp_limit)
        self.direct_max_m = eff_direct_max_m
        self.prefill_min_m = int(prefill_min_m)
        self.pdl = bool(pdl)

        by_proj = {
            "gate_proj": list(gate_buckets),
            "up_proj": list(up_buckets),
            "down_proj": list(down_buckets),
        }
        dev: torch.device | None = None
        self._proj_meta: dict[str, list[tuple[str, int, str]]] = {}
        self._gguf_formats: list[str] = []

        for proj in BUCKET_PROJECTIONS:
            blist = by_proj[proj]
            _require(len(blist) >= 1, f"{proj}: must have at least one bucket")
            shape_n, shape_k = (self.hidden, self.inter) if proj == "down_proj" else (self.inter, self.hidden)
            seen: set[int] = set()
            entries: list[tuple[str, int, str]] = []
            for bi, b in enumerate(blist):
                e_b = len(b.experts)
                _require(e_b >= 1, f"{proj}[{bi}]: empty expert bucket")
                for e in b.experts:
                    _require(
                        0 <= e < self.num_experts,
                        f"{proj}[{bi}]: expert {e} out of [0, {self.num_experts})",
                    )
                    _require(e not in seen, f"{proj}[{bi}]: duplicate expert {e}")
                    seen.add(e)
                if dev is None:
                    dev = b.wire.device
                else:
                    _require(b.wire.device == dev, f"{proj}[{bi}]: wire device {b.wire.device} != {dev}")
                tag = f"b_{proj}_{bi}"
                if family == "exl3":
                    spec = resolve_exl3_spec(b.fmt_name)
                    tail = (shape_n // ROWS, shape_k // CHUNK_K, spec.words * ROWS)
                    b_gpu_buf, _ = _validate_and_build_split_wire(
                        b.wire, b.wire_uva, b.gpu_experts, e_b, tail, f"{proj}[{bi}].wire",
                        build_ptrs=False,
                    )
                    _require(b.dscale is None, f"{proj}[{bi}]: EXL3 bucket must not carry dscale")
                    _validate_aux_vec(b.su, f"{proj}[{bi}].su", e_b, shape_k, expected_device=dev)
                    _validate_aux_vec(b.sv, f"{proj}[{bi}].sv", e_b, shape_n, expected_device=dev)
                    self.register_buffer(f"{tag}_wire", b.wire)
                    self.register_buffer(f"{tag}_wire_uva", b.wire_uva)
                    self.register_buffer(f"{tag}_gpu_experts", b_gpu_buf)
                    self.register_buffer(f"{tag}_su", b.su)
                    self.register_buffer(f"{tag}_sv", b.sv)
                    canon = spec.name
                else:
                    spec_g = get_exact_wire_spec(b.fmt_name)
                    self._gguf_formats.append(spec_g.name)
                    tail = (shape_n // ROWS, shape_k // CHUNK_K, spec_g.words * ROWS)
                    b_gpu_buf, b_ptrs = _validate_and_build_split_wire(
                        b.wire, b.wire_uva, b.gpu_experts, e_b, tail, f"{proj}[{bi}].wire"
                    )
                    if spec_g.has_dscale:
                        exp_ds = (e_b, shape_n // ROWS, shape_k // CHUNK_K, ROWS)
                        _require(
                            b.dscale is not None
                            and b.dscale.is_contiguous()
                            and b.dscale.dtype == torch.float16
                            and tuple(b.dscale.shape) == exp_ds
                            and b.dscale.device == dev,
                            f"{proj}[{bi}] ({spec_g.name}): invalid dscale",
                        )
                    else:
                        _require(b.dscale is None, f"{proj}[{bi}] ({spec_g.name}): unexpected dscale")
                    self.register_buffer(f"{tag}_wire", b.wire)
                    self.register_buffer(f"{tag}_wire_uva", b.wire_uva)
                    self.register_buffer(f"{tag}_gpu_experts", b_gpu_buf)
                    self.register_buffer(f"{tag}_wire_ptrs", b_ptrs, persistent=False)
                    self.register_buffer(f"{tag}_dscale", b.dscale)
                    canon = spec_g.name

                if dev.type == "meta":
                    remap = torch.empty((self.num_experts,), dtype=torch.int32, device=dev)
                else:
                    remap = torch.full((self.num_experts,), -1, dtype=torch.int32, device=dev)
                    remap[list(b.experts)] = torch.arange(e_b, dtype=torch.int32, device=dev)
                self.register_buffer(f"{tag}_remap", remap)
                entries.append((canon, e_b, tag))

            _require(
                len(seen) == self.num_experts,
                f"{proj}: buckets cover {len(seen)}/{self.num_experts} experts",
            )
            self._proj_meta[proj] = entries

        self._proj_experts: dict[str, list[tuple[int, ...]]] = {
            proj: [b.experts for b in by_proj[proj]]
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
        self._proj_gpu_experts: dict[str, list[tuple[int, ...] | None]] = {
            proj: [
                None if b.gpu_experts is None else tuple(int(x) for x in b.gpu_experts)
                for b in by_proj[proj]
            ]
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
        assert dev is not None
        # Persist canonical family, per-bucket codec identity, and optional auxiliary
        # buffer presence inside state_dict so loading an equal-shape checkpoint with a
        # different codec or aux-buffer layout fails atomically before mutating live state.
        sig_payload = json.dumps(
            {
                "family": self.family,
                "proj": {
                    p: [
                        [
                            canon,
                            getattr(self, f"{tag}_dscale", None) is not None,
                            getattr(self, f"{tag}_su", None) is not None,
                            getattr(self, f"{tag}_sv", None) is not None,
                        ]
                        for canon, _, tag in self._proj_meta[p]
                    ]
                    for p in ("gate_proj", "up_proj", "down_proj")
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self._expected_codec_sig_bytes: bytes = sig_payload
        self.register_buffer(
            "_bucket_codec_sig",
            torch.empty((len(sig_payload),), dtype=torch.uint8, device=dev)
            if dev.type == "meta"
            else torch.tensor(list(sig_payload), dtype=torch.uint8, device=dev),
        )
        self.shared_su13 = False
        self.su_gate_eq_up = False
        self._su_eq_graph_captured = False
        self._w13_fmts: tuple[str, ...] = ()
        self._down_fmts: tuple[str, ...] = ()
        self._w13_slot_bytes: tuple[int, ...] = ()
        self._down_slot_bytes: tuple[int, ...] = ()
        self._w13_fmt_sig: tuple[tuple[str, ...], tuple[int, ...]] = ((), ())
        self._down_fmt_sig: tuple[tuple[str, ...], tuple[int, ...]] = ((), ())
        self._w13_gate_has_su = False
        self._w13_up_has_su = False
        self._w13_gate_mixed_su = False
        self._w13_up_mixed_su = False
        self._down_mixed_su = False
        self._w13_gate_su_mask: tuple[bool, ...] = ()
        self._w13_up_su_mask: tuple[bool, ...] = ()
        if family == "exl3":
            self._w13_fmts = canonical_exl3_format_tuple(
                canon for p in ("gate_proj", "up_proj") for canon, _, _ in self._proj_meta[p]
            )
            self._down_fmts = canonical_exl3_format_tuple(
                canon for canon, _, _ in self._proj_meta["down_proj"]
            )
            gate_b = by_proj["gate_proj"]
            up_b = by_proj["up_proj"]
            w13_buckets = gate_b + up_b
            dn_buckets = by_proj["down_proj"]
            self._w13_gate_has_su = any(b.su is not None for b in gate_b)
            self._w13_up_has_su = any(b.su is not None for b in up_b)
            self._w13_gate_mixed_su = self._w13_gate_has_su and any(b.su is None for b in gate_b)
            self._w13_up_mixed_su = self._w13_up_has_su and any(b.su is None for b in up_b)
            dn_has_su = any(b.su is not None for b in dn_buckets)
            self._down_mixed_su = dn_has_su and any(b.su is None for b in dn_buckets)
            w13_has_su = self._w13_gate_has_su or self._w13_up_has_su
            w13_has_sv = any(b.sv is not None for b in w13_buckets)
            dn_has_sv = any(b.sv is not None for b in dn_buckets)

            g_mask = [False] * self.num_experts
            for b in gate_b:
                if b.su is not None:
                    for ge in b.experts:
                        g_mask[ge] = True
            u_mask = [False] * self.num_experts
            for b in up_b:
                if b.su is not None:
                    for ge in b.experts:
                        u_mask[ge] = True
            self._w13_gate_su_mask = tuple(g_mask)
            self._w13_up_su_mask = tuple(u_mask)

            self._w13_slot_bytes = self._compute_exl3_slot_bytes("w13")
            self._down_slot_bytes = self._compute_exl3_slot_bytes("down")
            self._w13_fmt_sig = (self._w13_fmts, self._w13_slot_bytes)
            self._down_fmt_sig = (self._down_fmts, self._down_slot_bytes)

            # Derived non-persistent multi-rate caches assembled from canonical per-bucket buffers:
            # one [2E, H] su_global_w13 (sliced by su_global_gate_proj/up_proj properties),
            # contiguous sv tables, and virtual-expert wire pointer / format-slot tables.
            # Per-virtual-expert su/sv absence is encoded in fmt_slots bits 6 (skip su) and 7 (skip sv).
            self.register_buffer(
                "su_global_w13",
                torch.empty((2 * self.num_experts, self.hidden), dtype=torch.float16, device=dev)
                if w13_has_su
                else None,
                persistent=False,
            )
            self.register_buffer(
                "su_global_down_proj",
                torch.empty((self.num_experts, self.inter), dtype=torch.float16, device=dev)
                if dn_has_su
                else None,
                persistent=False,
            )
            self.register_buffer(
                "sv_global_w13",
                torch.empty((2 * self.num_experts, self.inter), dtype=torch.float16, device=dev)
                if w13_has_sv
                else None,
                persistent=False,
            )
            self.register_buffer(
                "sv_global_down_proj",
                torch.empty((self.num_experts, self.hidden), dtype=torch.float16, device=dev)
                if dn_has_sv
                else None,
                persistent=False,
            )
            self.register_buffer(
                "wire_ptrs_w13",
                torch.empty((2 * self.num_experts,), dtype=torch.int64, device=dev),
                persistent=False,
            )
            self.register_buffer(
                "wire_ptrs_down",
                torch.empty((self.num_experts,), dtype=torch.int64, device=dev),
                persistent=False,
            )
            self.register_buffer(
                "fmt_slots_w13",
                self._build_exl3_fmt_slots("w13", dev),
                persistent=False,
            )
            self.register_buffer(
                "fmt_slots_down",
                self._build_exl3_fmt_slots("down", dev),
                persistent=False,
            )
            self._rebuild_derived_exl3(force=True, refresh_aux=True)

    @property
    def su_global_gate_proj(self) -> torch.Tensor | None:
        buf = getattr(self, "su_global_w13", None)
        return None if (buf is None or not self._w13_gate_has_su) else buf[: self.num_experts]

    @property
    def su_global_up_proj(self) -> torch.Tensor | None:
        buf = getattr(self, "su_global_w13", None)
        return None if (buf is None or not self._w13_up_has_su) else buf[self.num_experts :]

    def _compute_exl3_slot_bytes(self, group: Literal["w13", "down"]) -> tuple[int, ...]:
        fmts = self._w13_fmts if group == "w13" else self._down_fmts
        slot_of = {f: i for i, f in enumerate(fmts)}
        projs = (("gate_proj", 0), ("up_proj", self.num_experts)) if group == "w13" else (("down_proj", 0),)
        v_count = (2 * self.num_experts) if group == "w13" else self.num_experts
        host = [0] * v_count
        for proj, v_off in projs:
            for (canon, _, tag), exps in zip(self._proj_meta[proj], self._proj_experts[proj], strict=True):
                sl = slot_of[canon]
                if getattr(self, f"{tag}_su", None) is None:
                    sl |= 0x40
                if getattr(self, f"{tag}_sv", None) is None:
                    sl |= 0x80
                for ge in exps:
                    host[v_off + ge] = sl
        return tuple(host)

    def _build_exl3_fmt_slots(self, group: Literal["w13", "down"], device: torch.device) -> torch.Tensor:
        slot_bytes = self._w13_slot_bytes if group == "w13" else self._down_slot_bytes
        fsig = self._w13_fmt_sig if group == "w13" else self._down_fmt_sig
        if device.type == "meta":
            out = torch.empty((len(slot_bytes),), dtype=torch.uint8, device=device)
        else:
            out = torch.tensor(slot_bytes, dtype=torch.uint8, device=device)
        out._ora_mr_fmt_sig = fsig  # type: ignore[attr-defined]
        out._ora_mr_fmt_ver = out._version  # type: ignore[attr-defined]
        return out

    def _exl3_owner_sig(self, group: Literal["w13", "down"]) -> tuple[object, ...]:
        fsig = self._w13_fmt_sig if group == "w13" else self._down_fmt_sig
        projs = ("gate_proj", "up_proj") if group == "w13" else ("down_proj",)
        entries = []
        dev: torch.device | None = None
        for proj in projs:
            for canon, _, tag in self._proj_meta[proj]:
                w = getattr(self, f"{tag}_wire")
                w_uva = getattr(self, f"{tag}_wire_uva", None)
                if dev is None:
                    dev = w.device
                entries.append(
                    (
                        tag,
                        canon,
                        int(w.data_ptr()),
                        tuple(w.shape),
                        tuple(w.stride()),
                        w.dtype,
                        w.is_contiguous(),
                        w.device,
                        0 if w_uva is None else int(w_uva.data_ptr()),
                        () if w_uva is None else tuple(w_uva.shape),
                        () if w_uva is None else tuple(w_uva.stride()),
                        None if w_uva is None else w_uva.dtype,
                        True if w_uva is None else w_uva.is_contiguous(),
                        None if w_uva is None else w_uva.device,
                    )
                )
        return (group, fsig, dev, tuple(entries))

    def _exl3_aux_sig(self) -> tuple[object, ...]:
        entries = []
        for proj in BUCKET_PROJECTIONS:
            for _, _, tag in self._proj_meta[proj]:
                su = getattr(self, f"{tag}_su", None)
                sv = getattr(self, f"{tag}_sv", None)
                entries.append(
                    (
                        tag,
                        0 if su is None else int(su.data_ptr()),
                        None if su is None else su.device,
                        0 if sv is None else int(sv.data_ptr()),
                        None if sv is None else sv.device,
                    )
                )
        return tuple(entries)

    def _rebuild_derived_exl3(self, *, force: bool = False, refresh_aux: bool = False) -> None:
        """Refresh derived multi-rate pointer, format-slot, ``su`` and ``sv`` tables in place."""
        for group in ("w13", "down"):
            fsig = self._w13_fmt_sig if group == "w13" else self._down_fmt_sig
            projs = (("gate_proj", 0), ("up_proj", self.num_experts)) if group == "w13" else (("down_proj", 0),)
            v_count = (2 * self.num_experts) if group == "w13" else self.num_experts
            sig = self._exl3_owner_sig(group)
            target_dev = sig[2]
            assert isinstance(target_dev, torch.device)

            wp_name = f"wire_ptrs_{group}"
            existing = getattr(self, wp_name, None)

            # Verify every owned wire (and UVA half) in this group shares one device and a contiguous int32 layout.
            for proj, _ in projs:
                for _, _, tag in self._proj_meta[proj]:
                    w = getattr(self, f"{tag}_wire")
                    w_uva = getattr(self, f"{tag}_wire_uva", None)
                    bad_w = (w.device != target_dev) or (not w.is_contiguous()) or (w.dtype != torch.int32)
                    bad_u = w_uva is not None and (
                        (w_uva.device != target_dev)
                        or (not w_uva.is_contiguous())
                        or (w_uva.dtype != torch.int32)
                    )
                    if bad_w or bad_u:
                        if existing is not None:
                            existing._ora_mr_wire_sig = None  # type: ignore[attr-defined]
                        raise ValueError(
                            f"{tag}: multi-rate EXL3 wires must be contiguous int32 on one device "
                            f"{target_dev} (got wire={w.dtype}/{w.device}/contig={w.is_contiguous()}"
                            + (
                                ""
                                if w_uva is None
                                else f", wire_uva={w_uva.dtype}/{w_uva.device}/contig={w_uva.is_contiguous()}"
                            )
                            + ")"
                        )

            fs_name = f"fmt_slots_{group}"
            fs_buf = getattr(self, fs_name, None)
            if (
                force
                or fs_buf is None
                or fs_buf.device != target_dev
                or getattr(fs_buf, "_ora_mr_fmt_sig", None) != fsig
                or fs_buf._version != getattr(fs_buf, "_ora_mr_fmt_ver", None)
            ):
                new_fs = self._build_exl3_fmt_slots(group, target_dev)
                if (
                    fs_buf is not None
                    and fs_buf.device == target_dev
                    and not fs_buf.is_meta
                    and fs_buf.shape == new_fs.shape
                ):
                    fs_buf.copy_(new_fs)
                    fs_buf._ora_mr_fmt_sig = fsig  # type: ignore[attr-defined]
                    fs_buf._ora_mr_fmt_ver = fs_buf._version  # type: ignore[attr-defined]
                else:
                    self.register_buffer(fs_name, new_fs, persistent=False)

            if (
                not force
                and existing is not None
                and existing.device == target_dev
                and getattr(existing, "_ora_mr_wire_sig", None) == sig
                and existing._version == getattr(existing, "_ora_mr_wire_ver", None)
            ):
                continue
            if target_dev.type == "meta":
                meta_buf = torch.empty((v_count,), dtype=torch.int64, device=target_dev)
                meta_buf._ora_mr_wire_sig = sig  # type: ignore[attr-defined]
                meta_buf._ora_mr_wire_ver = meta_buf._version  # type: ignore[attr-defined]
                self.register_buffer(wp_name, meta_buf, persistent=False)
                continue

            ptrs = [0] * v_count
            for proj, v_off in projs:
                for (_, _, tag), exps, gpu_ids in zip(
                    self._proj_meta[proj],
                    self._proj_experts[proj],
                    self._proj_gpu_experts[proj],
                    strict=True,
                ):
                    w = getattr(self, f"{tag}_wire")
                    w_uva = getattr(self, f"{tag}_wire_uva", None)
                    expert_bytes = int(math.prod(w.shape[1:]) * w.element_size())
                    w_base = int(w.data_ptr())
                    _require(
                        w_base % 16 == 0 and expert_bytes % 16 == 0,
                        f"{tag}_wire must be 16B aligned (base={hex(w_base)}, stride={expert_bytes})",
                    )
                    if w_uva is None:
                        for li, ge in enumerate(exps):
                            ptrs[v_off + ge] = w_base + li * expert_bytes
                    else:
                        assert gpu_ids is not None
                        uva_base = int(w_uva.data_ptr())
                        _require(uva_base % 16 == 0, f"{tag}_wire_uva must be 16B aligned")
                        gpu_set = set(gpu_ids)
                        g_idx = 0
                        u_idx = 0
                        for li, ge in enumerate(exps):
                            if li in gpu_set:
                                ptrs[v_off + ge] = w_base + g_idx * expert_bytes
                                g_idx += 1
                            else:
                                ptrs[v_off + ge] = uva_base + u_idx * expert_bytes
                                u_idx += 1
                        _require(
                            g_idx == int(w.shape[0]) and u_idx == int(w_uva.shape[0]),
                            f"{tag}: split wire pointer count mismatch",
                        )
            new_wp = torch.tensor(ptrs, dtype=torch.int64, device=target_dev)
            if (
                existing is not None
                and existing.device == target_dev
                and not existing.is_meta
                and tuple(existing.shape) == (v_count,)
            ):
                # Update in place so previously captured CUDA graphs retain a valid pointer-table address.
                existing.copy_(new_wp)
                existing._ora_mr_wire_sig = sig  # type: ignore[attr-defined]
                existing._ora_mr_wire_ver = existing._version  # type: ignore[attr-defined]
            else:
                new_wp._ora_mr_wire_sig = sig  # type: ignore[attr-defined]
                new_wp._ora_mr_wire_ver = new_wp._version  # type: ignore[attr-defined]
                self.register_buffer(wp_name, new_wp, persistent=False)

        aux_sig = self._exl3_aux_sig()
        if refresh_aux or force or getattr(self, "_ora_mr_aux_sig", None) != aux_sig:
            self._rebuild_global_aux()
            self._ora_mr_aux_sig = aux_sig

    def _rebuild_split_ptrs(self, *, force: bool = False) -> None:
        if self.family == "exl3":
            return
        for proj in BUCKET_PROJECTIONS:
            for _, e_b, tag in self._proj_meta[proj]:
                w_uva = getattr(self, f"{tag}_wire_uva", None)
                g_buf = getattr(self, f"{tag}_gpu_experts", None)
                if w_uva is not None and g_buf is not None:
                    w = getattr(self, f"{tag}_wire")
                    old_p = getattr(self, f"{tag}_wire_ptrs", None)
                    new_p = _refresh_split_wire_ptrs(old_p, w, w_uva, g_buf, e_b, force=force)
                    if new_p is not old_p:
                        self.register_buffer(f"{tag}_wire_ptrs", new_p, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        prev_buffers = dict(self._buffers)
        prev_dev = getattr(self, f"{self._proj_meta['gate_proj'][0][2]}_wire").device
        prev_captured = self._su_eq_graph_captured
        try:
            res = super()._apply(fn, recurse=recurse)
            if self.family == "exl3":
                new_dev = getattr(self, f"{self._proj_meta['gate_proj'][0][2]}_wire").device
                if new_dev != prev_dev:
                    self._su_eq_graph_captured = False
                self._rebuild_derived_exl3(force=False, refresh_aux=False)
            else:
                self._rebuild_split_ptrs(force=False)
            return res
        except Exception:
            # Transactional rollback: preserve original buffer owners and live pointer tables.
            self._buffers.clear()
            self._buffers.update(prev_buffers)
            self._su_eq_graph_captured = prev_captured
            raise

    def __deepcopy__(self, memo: dict[int, Any]):
        if _has_uva_buffer(self):
            raise RuntimeError("copy.deepcopy is not supported on UVA-offloaded ExactWireBucketedMoe")
        cls = self.__class__
        dup = cls.__new__(cls)
        memo[id(self)] = dup
        for k, v in self.__dict__.items():
            setattr(dup, k, copy.deepcopy(v, memo))
        dup._su_eq_graph_captured = False
        if dup.family == "exl3":
            dup._rebuild_derived_exl3(force=True, refresh_aux=True)
        else:
            dup._rebuild_split_ptrs(force=True)
        return dup

    def _rebuild_global_aux(self) -> None:
        """Reassemble derived ``su_global_*`` / ``sv_global_*`` buffers in place from per-bucket buffers."""
        for dst_buf, proj_specs, suffix in (
            (self.su_global_w13, (("gate_proj", 0), ("up_proj", self.num_experts)), "su"),
            (self.su_global_down_proj, (("down_proj", 0),), "su"),
            (self.sv_global_w13, (("gate_proj", 0), ("up_proj", self.num_experts)), "sv"),
            (self.sv_global_down_proj, (("down_proj", 0),), "sv"),
        ):
            if dst_buf is None or dst_buf.is_meta:
                continue
            has_any_absent = any(
                getattr(self, f"{tag}_{suffix}", None) is None
                for proj, _ in proj_specs
                for _, _, tag in self._proj_meta[proj]
            )
            if has_any_absent:
                dst_buf.zero_()
            for proj, v_off in proj_specs:
                for (_, _, tag), exps in zip(self._proj_meta[proj], self._proj_experts[proj], strict=True):
                    b_vec = getattr(self, f"{tag}_{suffix}", None)
                    if b_vec is None:
                        continue
                    dst_buf[[v_off + ge for ge in exps]] = b_vec
        self._refresh_su_flags()

    def _refresh_su_flags(self) -> None:
        self.shared_su13 = (not self._w13_gate_has_su) and (not self._w13_up_has_su)
        if self.shared_su13:
            self.su_gate_eq_up = True
            return
        if self._w13_gate_su_mask != self._w13_up_su_mask:
            self.su_gate_eq_up = False
            return
        buf = self.su_global_w13
        if buf is None or buf.is_meta:
            self.su_gate_eq_up = False
            return
        sg = buf[: self.num_experts]
        su_u = buf[self.num_experts :]
        if all(self._w13_gate_su_mask):
            self.su_gate_eq_up = bool(torch.equal(sg, su_u))
        else:
            idx = [e for e, present in enumerate(self._w13_gate_su_mask) if present]
            self.su_gate_eq_up = bool(torch.equal(sg[idx], su_u[idx]))

    def _incoming_su_gate_eq_up(self, state_dict: Mapping[str, Any], prefix: str) -> bool:
        if self.shared_su13:
            return True
        if self._w13_gate_su_mask != self._w13_up_su_mask:
            return False
        inc_g = torch.zeros((self.num_experts, self.hidden), dtype=torch.float16, device="cpu")
        inc_u = torch.zeros((self.num_experts, self.hidden), dtype=torch.float16, device="cpu")
        for proj, dst in (("gate_proj", inc_g), ("up_proj", inc_u)):
            for (_, _, tag), exps in zip(self._proj_meta[proj], self._proj_experts[proj], strict=True):
                cur = getattr(self, f"{tag}_su", None)
                if cur is None:
                    continue
                src = state_dict.get(f"{prefix}{tag}_su", cur)
                if not isinstance(src, torch.Tensor) or src.is_meta:
                    return False
                dst[list(exps)] = src.detach().cpu()
        if all(self._w13_gate_su_mask):
            return bool(torch.equal(inc_g, inc_u))
        idx = [e for e, present in enumerate(self._w13_gate_su_mask) if present]
        return bool(torch.equal(inc_g[idx], inc_u[idx]))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        prev = getattr(self, "_loading_strict", None)
        self._loading_strict = bool(strict)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        finally:
            if prev is None:
                self.__dict__.pop("_loading_strict", None)
            else:
                self._loading_strict = prev

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        _guard_uva_load_state_dict(self, local_metadata)
        # Validate codec/family signature, every expert remap, and all persistent buffer
        # shapes/dtypes/layouts/materialization (plus unexpected keys under strict=True)
        # BEFORE copying any tensor into live buffers so a rejected load leaves the
        # module completely untouched.
        effective_strict = getattr(self, "_loading_strict", bool(strict))
        sig_key = f"{prefix}_bucket_codec_sig"
        incoming_sig = state_dict.get(sig_key)
        expected_sig = torch.tensor(list(self._expected_codec_sig_bytes), dtype=torch.uint8, device="cpu")
        _require(
            isinstance(incoming_sig, torch.Tensor)
            and not incoming_sig.is_meta
            and incoming_sig.layout == torch.strided
            and incoming_sig.dtype == torch.uint8
            and bool(torch.equal(incoming_sig.detach().cpu(), expected_sig)),
            "ExactWireBucketedMoe state_dict codec/family metadata does not match target module",
        )
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for (_, e_b, tag), exps, exp_gpu_ids in zip(
                self._proj_meta[proj],
                self._proj_experts[proj],
                self._proj_gpu_experts[proj],
                strict=True,
            ):
                remap_key = f"{prefix}{tag}_remap"
                incoming_remap = state_dict.get(remap_key)
                expected = torch.full((self.num_experts,), -1, dtype=torch.int32, device="cpu")
                expected[list(exps)] = torch.arange(e_b, dtype=torch.int32, device="cpu")
                _require(
                    isinstance(incoming_remap, torch.Tensor)
                    and not incoming_remap.is_meta
                    and incoming_remap.layout == torch.strided
                    and incoming_remap.dtype == torch.int32
                    and bool(torch.equal(incoming_remap.detach().cpu(), expected)),
                    f"{proj} bucket {tag}: loaded expert remap does not match registered bucket layout",
                )
                if exp_gpu_ids is not None:
                    inc_g = state_dict.get(f"{prefix}{tag}_gpu_experts")
                    exp_g = torch.tensor(exp_gpu_ids, dtype=torch.int32, device="cpu")
                    _require(
                        isinstance(inc_g, torch.Tensor)
                        and not inc_g.is_meta
                        and inc_g.layout == torch.strided
                        and inc_g.dtype == torch.int32
                        and bool(torch.equal(inc_g.detach().cpu(), exp_g)),
                        f"{proj} bucket {tag}: loaded split expert placement does not match registered layout",
                    )
        none_buf_keys = {
            f"{prefix}{buf_name}"
            for buf_name, buf in self._buffers.items()
            if buf is None and buf_name not in self._non_persistent_buffers_set
        }
        present_none_keys = sorted(k for k in none_buf_keys if k in state_dict)
        _require(
            not present_none_keys,
            f"ExactWireBucketedMoe state_dict carries auxiliary buffer(s) {present_none_keys!r} "
            "that are absent on the target module",
        )
        if effective_strict:
            expected_keys = {
                f"{prefix}{buf_name}"
                for buf_name, buf in self._buffers.items()
                if buf is not None and buf_name not in self._non_persistent_buffers_set
            }
            unexpected = sorted(
                k for k in state_dict if k.startswith(prefix) and k not in expected_keys
            )
            _require(
                not unexpected,
                f"ExactWireBucketedMoe state_dict contains unexpected key(s): {unexpected!r}",
            )
        assign = (
            bool(local_metadata.get("assign_to_params_buffers", False))
            if isinstance(local_metadata, dict)
            else False
        )
        persistent_bufs = [
            (bn, b)
            for bn, b in self._buffers.items()
            if b is not None and bn not in self._non_persistent_buffers_set
        ]
        target_has_meta = any(b.is_meta for _, b in persistent_bufs)
        materializing_meta = bool(
            assign
            and target_has_meta
            and any(
                isinstance(state_dict.get(f"{prefix}{bn}"), torch.Tensor)
                and not state_dict[f"{prefix}{bn}"].is_meta
                for bn, _ in persistent_bufs
            )
        )
        if materializing_meta:
            missing_mat = [
                f"{prefix}{bn}" for bn, _ in persistent_bufs if f"{prefix}{bn}" not in state_dict
            ]
            _require(
                not missing_mat,
                f"ExactWireBucketedMoe meta materialization missing buffer(s): {missing_mat!r}",
            )
        assign_target_dev: torch.device | None = None
        for buf_name, buf in persistent_bufs:
            full_key = f"{prefix}{buf_name}"
            if full_key not in state_dict:
                if effective_strict:
                    raise ValueError(
                        f"ExactWireBucketedMoe state_dict missing required buffer {full_key!r}"
                    )
                continue
            inc = state_dict[full_key]
            allow_meta_materialize = materializing_meta and isinstance(inc, torch.Tensor) and not inc.is_meta
            _require(
                isinstance(inc, torch.Tensor)
                and (
                    (not inc.is_meta)
                    if materializing_meta
                    else (inc.is_meta == buf.is_meta)
                )
                and inc.layout == buf.layout
                and not inc.is_quantized
                and tuple(inc.shape) == tuple(buf.shape)
                and inc.dtype == buf.dtype,
                f"ExactWireBucketedMoe buffer {full_key!r} mismatch: got "
                f"{getattr(inc, 'shape', type(inc).__name__)} {getattr(inc, 'dtype', '')} "
                f"device={getattr(inc, 'device', '')} layout={getattr(inc, 'layout', '')}, "
                f"expected {tuple(buf.shape)} {buf.dtype} layout={buf.layout}",
            )
            if assign:
                aligned = inc.is_meta or (inc.data_ptr() % 16) == 0
                if allow_meta_materialize:
                    if assign_target_dev is None:
                        assign_target_dev = inc.device
                    dev_ok = inc.device == assign_target_dev
                else:
                    dev_ok = inc.device == buf.device
                _require(
                    inc.is_contiguous() and dev_ok and aligned,
                    f"ExactWireBucketedMoe assign=True buffer {full_key!r} must be contiguous, "
                    f"16-byte aligned on device {assign_target_dev if allow_meta_materialize else buf.device} "
                    f"(got contiguous={inc.is_contiguous()}, aligned={aligned}, device={inc.device})",
                )
        if self.family == "exl3" and self._su_eq_graph_captured:
            _require(
                not self._load_state_dict_pre_hooks,
                "ExactWireBucketedMoe captured a CUDA graph with equal gate/up su and rejects "
                "load_state_dict pre-hooks that may mutate su; rebuild the module instead",
            )
            if not assign:
                w13_su_names = {
                    f"{tag}_su"
                    for proj in ("gate_proj", "up_proj")
                    for _, _, tag in self._proj_meta[proj]
                    if getattr(self, f"{tag}_su", None) is not None
                }
                w13_su_items = [(bn, b) for bn, b in persistent_bufs if bn in w13_su_names]
                _require_disjoint_buffers(w13_su_items, persistent_bufs)
            _require(
                self._incoming_su_gate_eq_up(state_dict, prefix),
                "ExactWireBucketedMoe captured a CUDA graph with equal gate/up su; cannot reload "
                "unequal gate/up su — rebuild the module to switch to unequal su",
            )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if self.family == "exl3":
            if materializing_meta and assign_target_dev is not None:
                for aux_name in ("su_global_w13", "su_global_down_proj", "sv_global_w13", "sv_global_down_proj"):
                    ab = getattr(self, aux_name, None)
                    if ab is not None and ab.is_meta:
                        self.register_buffer(
                            aux_name,
                            torch.empty(ab.shape, dtype=ab.dtype, device=assign_target_dev),
                            persistent=False,
                        )
            self._rebuild_derived_exl3(force=True, refresh_aux=True)
            if self._su_eq_graph_captured and not self.su_gate_eq_up:
                raise ValueError(
                    "ExactWireBucketedMoe captured a CUDA graph with equal gate/up su; loaded "
                    "buffers left gate/up su unequal — rebuild the module to switch to unequal su"
                )
        elif materializing_meta:
            self._rebuild_split_ptrs(force=True)

    def prewarm_tables(self, device: torch.device | str | None = None) -> None:
        if self.family != "gguf":
            return
        first_tag = self._proj_meta["gate_proj"][0][2]
        dev = getattr(self, f"{first_tag}_wire").device if device is None else torch.device(device)
        prewarm_format_tables(self._gguf_formats, dev)

    def _plan_schedule(
        self, m: int, topk: int, sm_count: int, sm_major: int, sm_version: int | None = None
    ) -> ExactWireSchedule:
        buckets = tuple(
            tuple((fmt, e_b) for fmt, e_b, _ in self._proj_meta[proj]) for proj in BUCKET_PROJECTIONS
        )
        return _plan_bucketed_schedule(
            self.family, buckets,
            m=m, topk=topk, hidden=self.hidden, inter=self.inter, num_experts=self.num_experts,
            sm_count=sm_count, sm_major=sm_major, sm_version=sm_version,
            direct_max_m=self.direct_max_m, prefill_min_m=self.prefill_min_m,
        )

    @property
    def kernel_shape(self) -> tuple[object, ...]:
        """What selects the kernels of this layer: layers of equal shape launch equal kernels."""
        if self.family == "exl3":
            return (
                "buckets_exl3_mr",
                self._w13_fmts,
                self._down_fmts,
                self.hidden,
                self.inter,
                self.num_experts,
                self.direct_max_m,
                self.prefill_min_m,
                self.act_dtype,
                self.shared_su13,
                self.su_gate_eq_up,
            )
        buckets = tuple(
            tuple((fmt, e_b) for fmt, e_b, _ in self._proj_meta[proj]) for proj in BUCKET_PROJECTIONS
        )
        return (
            "buckets", self.family, buckets, self.hidden, self.inter, self.num_experts,
            self.direct_max_m, self.prefill_min_m, self.act_dtype, self.shared_su13,
        )

    def kernel_specs(
        self,
        topk: int,
        rows: Iterable[int],
        *,
        sm_count: int,
        sm_major: int,
        sm_version: int | None = None,
    ) -> list[KernelSpec]:
        """The kernels that calls of ``rows`` tokens launch, with repeats."""
        return moe_kernel_specs(
            self.kernel_shape, topk, rows, sm_count=sm_count, sm_major=sm_major, sm_version=sm_version
        )

    def _run_pass_exl3(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        ws: Exl3ExactMoeWorkspace,
        sched: ExactWireSchedule,
    ) -> None:
        m, topk = sched.m, sched.topk
        views = ws.bind(sched, shared_su13=self.shared_su13)
        e_local = self.num_experts
        w13_sig = self._exl3_owner_sig("w13")
        dn_sig = self._exl3_owner_sig("down")
        w13_fsig = self._w13_fmt_sig
        dn_fsig = self._down_fmt_sig
        proj_rb_fused = self.inter // ROWS
        common_meta = dict(
            m=m, topk=topk, e_off=0, e_local=e_local, max_tiles=sched.max_tiles, kT=sched.kT,
        )

        if sched.engine == "prefill_exl3" or (sched.engine == "p1_grouped" and sched.pre_had):
            is_gp1 = sched.engine == "p1_grouped"
            grouped_w13 = not self.shared_su13
            had_meta13 = views["meta"] if grouped_w13 else None
            had13_kw = dict(
                shape_k=self.hidden, act_mul=False, grouped=grouped_w13, per_chunk=is_gp1, **common_meta,
            )
            had2_kw = dict(
                shape_k=self.inter, act_mul=True, grouped=True, per_chunk=is_gp1, **common_meta,
            )
            gate_flags = self.fmt_slots_w13 if self._w13_gate_mixed_su else None
            up_flags = self.fmt_slots_w13 if self._w13_up_mixed_su else None
            dn_flags = self.fmt_slots_down if self._down_mixed_su else None
            fin_args = (views["y2"], topk_weights, topk_ids, views["meta"], out)
            fin_kw = dict(hidden=self.hidden, act_dtype=self.act_dtype, **common_meta)

            check_route_args(
                topk_ids, views["meta"], m, topk, e_local, sched.max_tiles, sched.kT,
                e_off=0, route_scratch=views["route_scratch"],
            )
            aux_in_gate = check_exl3_had128_in_args(
                x, self.su_global_gate_proj, had_meta13, views["xh13"], views["xh13_pow2"],
                su_flags=gate_flags, su_flags_offset=0, check_route_sig=False, **had13_kw,
            )
            aux_in_up = (
                None
                if self.su_gate_eq_up
                else check_exl3_had128_in_args(
                    x, self.su_global_up_proj, had_meta13, views["xh13"], views["xh13_pow2"],
                    su_flags=up_flags, su_flags_offset=e_local if up_flags is not None else 0,
                    check_route_sig=False, **had13_kw,
                )
            )
            aux_in_down = check_exl3_had128_in_args(
                views["y13"], self.su_global_down_proj, views["meta"], views["xh2"], views["xh2_pow2"],
                su_flags=dn_flags, su_flags_offset=0, check_route_sig=False, **had2_kw,
            )

            if self.su_gate_eq_up:
                w13_jobs = ((2 * self.inter, proj_rb_fused, 0, 0),)
            else:
                w13_jobs = ((self.inter, 0, 0, 0), (self.inter, 0, self.inter, e_local))

            checked_w13 = []
            if is_gp1:
                for sn, prb, y_off, t_off in w13_jobs:
                    res = check_exl3_multirate_decode_args(
                        views["xh13"], self.wire_ptrs_w13, self.fmt_slots_w13, None, self.sv_global_w13,
                        topk_ids, views["meta"], views["y13"], None, None,
                        fmt_names=self._w13_fmts, shape_n=sn, shape_k=self.hidden, tile_n=sched.tn13,
                        split_k=1, act_mul=False, direct=False, proj_rb=prb, table_offset=t_off,
                        pre_had=True, xh_pow2=views["xh13_pow2"], grouped_src=grouped_w13,
                        y_col_offset=y_off, check_route_sig=False,
                        expected_wire_sig=w13_sig, expected_fmt_sig=w13_fsig, **common_meta,
                    )
                    checked_w13.append((sn, prb, y_off, res))
                dn_res = check_exl3_multirate_decode_args(
                    views["xh2"], self.wire_ptrs_down, self.fmt_slots_down, None, self.sv_global_down_proj,
                    topk_ids, views["meta"], views["y2"], None, None,
                    fmt_names=self._down_fmts, shape_n=self.hidden, shape_k=self.inter, tile_n=sched.tn2,
                    split_k=1, act_mul=False, direct=False, proj_rb=0, table_offset=0,
                    pre_had=True, xh_pow2=views["xh2_pow2"], grouped_src=True,
                    y_col_offset=0, check_route_sig=False,
                    expected_wire_sig=dn_sig, expected_fmt_sig=dn_fsig, **common_meta,
                )
            else:
                for sn, prb, y_off, t_off in w13_jobs:
                    res_pf = check_exl3_multirate_prefill_args(
                        views["xh13"], views["xh13_pow2"], self.wire_ptrs_w13, self.fmt_slots_w13,
                        self.sv_global_w13, views["meta"], views["y13"],
                        fmt_names=self._w13_fmts, shape_n=sn, shape_k=self.hidden, tile_n=sched.tn13,
                        grouped_src=grouped_w13, proj_rb=prb, table_offset=t_off, y_col_offset=y_off,
                        check_route_sig=False, expected_wire_sig=w13_sig, expected_fmt_sig=w13_fsig,
                        **common_meta,
                    )
                    checked_w13.append((sn, prb, y_off, res_pf))
                dn_res_pf = check_exl3_multirate_prefill_args(
                    views["xh2"], views["xh2_pow2"], self.wire_ptrs_down, self.fmt_slots_down,
                    self.sv_global_down_proj, views["meta"], views["y2"],
                    fmt_names=self._down_fmts, shape_n=self.hidden, shape_k=self.inter, tile_n=sched.tn2,
                    grouped_src=True, proj_rb=0, table_offset=0, y_col_offset=0,
                    check_route_sig=False, expected_wire_sig=dn_sig, expected_fmt_sig=dn_fsig,
                    **common_meta,
                )
            check_finalize_args(*fin_args, check_route_sig=False, **fin_kw)

            if self.su_gate_eq_up and not self.shared_su13 and torch.cuda.is_current_stream_capturing():
                self._su_eq_graph_captured = True

            _launch_route_unchecked(
                topk_ids, views["meta"], m, topk, 0, e_local,
                sched.max_tiles, sched.kT, pdl=self.pdl, route_scratch=views["route_scratch"],
            )
            _launch_exl3_had128_in_unchecked(
                x, aux_in_gate, had_meta13, views["xh13"], views["xh13_pow2"],
                clamp_limit=0.0, su_flags=gate_flags, su_flags_offset=0, pdl=self.pdl, **had13_kw,
            )

            def _emit_w13_entry(entry: tuple) -> None:
                sn, prb, y_off, r = entry
                if is_gp1:
                    fmts_c, wp_p, fs_p, aa, oa, gz = r
                    _launch_exl3_multirate_decode_unchecked(
                        views["xh13"], wp_p, fs_p, aa, oa, topk_ids, views["meta"], views["y13"], None, None,
                        fmt_names=fmts_c, shape_n=sn, shape_k=self.hidden, tile_n=sched.tn13, split_k=1,
                        act_mul=False, direct=False, grid_z=gz, proj_rb=prb, clamp_limit=0.0,
                        pre_had=True, y_col_offset=y_off, pdl=self.pdl, **common_meta,
                    )
                else:
                    fmts_c, wp_p, fs_p, oa = r
                    _launch_exl3_multirate_prefill_unchecked(
                        views["xh13"], views["xh13_pow2"], wp_p, fs_p, oa, views["meta"], views["y13"],
                        fmt_names=fmts_c, shape_n=sn, shape_k=self.hidden, tile_n=sched.tn13,
                        grouped_src=grouped_w13, proj_rb=prb, y_col_offset=y_off, pdl=self.pdl,
                        **common_meta,
                    )

            _emit_w13_entry(checked_w13[0])
            if aux_in_up is not None:
                # Explicit stream barrier before overwriting xh13/xh13_pow2 for up_proj.
                _launch_exl3_had128_in_unchecked(
                    x, aux_in_up, had_meta13, views["xh13"], views["xh13_pow2"],
                    clamp_limit=0.0, su_flags=up_flags,
                    su_flags_offset=e_local if up_flags is not None else 0, pdl=False, **had13_kw,
                )
                _emit_w13_entry(checked_w13[1])

            _launch_exl3_had128_in_unchecked(
                views["y13"], aux_in_down, views["meta"], views["xh2"], views["xh2_pow2"],
                clamp_limit=self.clamp_limit, su_flags=dn_flags, su_flags_offset=0, pdl=self.pdl,
                **had2_kw,
            )
            if is_gp1:
                fmts_d, wp_d, fs_d, aa_d, oa_d, gz_d = dn_res
                _launch_exl3_multirate_decode_unchecked(
                    views["xh2"], wp_d, fs_d, aa_d, oa_d, topk_ids, views["meta"], views["y2"], None, None,
                    fmt_names=fmts_d, shape_n=self.hidden, shape_k=self.inter, tile_n=sched.tn2, split_k=1,
                    act_mul=False, direct=False, grid_z=gz_d, proj_rb=0, clamp_limit=0.0,
                    pre_had=True, y_col_offset=0, pdl=self.pdl, **common_meta,
                )
            else:
                fmts_d, wp_d, fs_d, oa_d = dn_res_pf
                _launch_exl3_multirate_prefill_unchecked(
                    views["xh2"], views["xh2_pow2"], wp_d, fs_d, oa_d, views["meta"], views["y2"],
                    fmt_names=fmts_d, shape_n=self.hidden, shape_k=self.inter, tile_n=sched.tn2,
                    grouped_src=True, proj_rb=0, y_col_offset=0, pdl=self.pdl, **common_meta,
                )
            _launch_finalize_unchecked(*fin_args, pdl=self.pdl, **fin_kw)
            return

        # Direct Option B (2 launches with fuse_finalize=True) OR in-tile grouped P1 (4 launches).
        if not sched.direct:
            check_route_args(
                topk_ids, views["meta"], m, topk, e_local, sched.max_tiles, sched.kT,
                e_off=0, route_scratch=views["route_scratch"],
            )
        meta_arg = None if sched.direct else views["meta"]
        w13_res = check_exl3_multirate_decode_args(
            x, self.wire_ptrs_w13, self.fmt_slots_w13, self.su_global_w13, self.sv_global_w13,
            topk_ids, meta_arg, views["y13"], views["sp13"], views["sc13"],
            fmt_names=self._w13_fmts, shape_n=2 * self.inter, shape_k=self.hidden, tile_n=sched.tn13,
            split_k=sched.sk13, act_mul=False, direct=sched.direct, proj_rb=proj_rb_fused,
            check_route_sig=False, expected_wire_sig=w13_sig, expected_fmt_sig=w13_fsig, **common_meta,
        )
        dn_res = check_exl3_multirate_decode_args(
            views["y13"], self.wire_ptrs_down, self.fmt_slots_down,
            self.su_global_down_proj, self.sv_global_down_proj,
            topk_ids, meta_arg, views["y2"], views["sp2"], views["sc2"],
            fmt_names=self._down_fmts, shape_n=self.hidden, shape_k=self.inter, tile_n=sched.tn2,
            split_k=sched.sk2, act_mul=True, direct=sched.direct, proj_rb=0,
            topk_weights=topk_weights if sched.fuse_finalize else None,
            rb_done=views["rb_done"],
            out=out if sched.fuse_finalize else None,
            fuse_finalize=sched.fuse_finalize,
            check_route_sig=False, expected_wire_sig=dn_sig, expected_fmt_sig=dn_fsig, **common_meta,
        )
        fin_args = (views["y2"], topk_weights, topk_ids, meta_arg, out)
        fin_kw = dict(
            hidden=self.hidden, m=m, topk=topk, e_off=0, e_local=e_local,
            max_tiles=sched.max_tiles, kT=0 if sched.direct else sched.kT, act_dtype=self.act_dtype,
        )
        if not sched.fuse_finalize:
            check_finalize_args(*fin_args, check_route_sig=False, **fin_kw)

        if not sched.direct:
            _launch_route_unchecked(
                topk_ids, views["meta"], m, topk, 0, e_local,
                sched.max_tiles, sched.kT, pdl=self.pdl, route_scratch=views["route_scratch"],
            )
        fmts_13, wp_13, fs_13, aa_13, oa_13, gz_13 = w13_res
        _launch_exl3_multirate_decode_unchecked(
            x, wp_13, fs_13, aa_13, oa_13, topk_ids, meta_arg, views["y13"], views["sp13"], views["sc13"],
            fmt_names=fmts_13, shape_n=2 * self.inter, shape_k=self.hidden, tile_n=sched.tn13,
            split_k=sched.sk13, act_mul=False, direct=sched.direct, grid_z=gz_13, proj_rb=proj_rb_fused,
            clamp_limit=0.0, pdl=self.pdl, **common_meta,
        )
        fmts_2, wp_2, fs_2, aa_2, oa_2, gz_2 = dn_res
        _launch_exl3_multirate_decode_unchecked(
            views["y13"], wp_2, fs_2, aa_2, oa_2, topk_ids, meta_arg, views["y2"], views["sp2"], views["sc2"],
            fmt_names=fmts_2, shape_n=self.hidden, shape_k=self.inter, tile_n=sched.tn2,
            split_k=sched.sk2, act_mul=True, direct=sched.direct, grid_z=gz_2, proj_rb=0,
            clamp_limit=self.clamp_limit,
            topk_weights=topk_weights if sched.fuse_finalize else None,
            rb_done=views["rb_done"],
            out=out if sched.fuse_finalize else None,
            fuse_finalize=sched.fuse_finalize,
            pdl=False if sched.direct else self.pdl,
            **common_meta,
        )
        if not sched.fuse_finalize:
            _launch_finalize_unchecked(*fin_args, pdl=self.pdl, **fin_kw)

    def _run_pass_gguf(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        ws: GgufExactMoeWorkspace,
        sched: ExactWireSchedule,
        sm_count: int,
        sm_version: int | None = None,
    ) -> None:
        m, topk = sched.m, sched.topk
        views = ws.bind(sched)
        fin_kt = 0 if sched.direct else sched.kT
        fin_args = (views["y2"], topk_weights, topk_ids, None if sched.direct else views["meta"], out)
        fin_kw = dict(
            hidden=self.hidden, m=m, topk=topk, e_off=0, e_local=self.num_experts,
            max_tiles=sched.max_tiles, kT=fin_kt,
        )
        fin_pdl = self.pdl and (len(self._proj_meta["down_proj"]) == 1)

        if sched.engine == "prefill_bf16":
            check_route_args(
                topk_ids, views["meta"], m, topk, self.num_experts, sched.max_tiles, sched.kT,
                e_off=0, route_scratch=views["route_scratch"],
            )
            checked_pf: dict[str, list[tuple]] = {}
            for proj, x_in, y_buf, y_off, sn, sk, tn, gsrc in (
                ("gate_proj", x, views["y13"], 0, self.inter, self.hidden, sched.tn13, False),
                ("up_proj", x, views["y13"], self.inter, self.inter, self.hidden, sched.tn13, False),
                ("down_proj", views["act_inter"], views["y2"], 0, self.hidden, self.inter, sched.tn2, True),
            ):
                clist = []
                for fmt_name, e_b, tag in self._proj_meta[proj]:
                    spec = get_exact_wire_spec(fmt_name)
                    wire = getattr(self, f"{tag}_wire")
                    wire_ptrs = getattr(self, f"{tag}_wire_ptrs", None)
                    dscale = getattr(self, f"{tag}_dscale")
                    remap = getattr(self, f"{tag}_remap")
                    c_eff = check_prefill_args(
                        x_in, wire, dscale, views["meta"], y_buf,
                        spec=spec, shape_n=sn, shape_k=sk, m=m, topk=topk, e_off=0, e_local=e_b,
                        max_tiles=sched.max_tiles, tile_n=tn, kT=sched.kT, grouped_src=gsrc,
                        copies=spec.default_p1_copies, expert_remap=remap, y_col_offset=y_off,
                        check_route_sig=False, expert_wire_ptrs=wire_ptrs,
                    )
                    clist.append((spec, e_b, wire, wire_ptrs, dscale, remap, c_eff))
                checked_pf[proj] = clist
            check_silu_mul_grouped_args(
                views["y13"], views["meta"], views["act_inter"],
                inter=self.inter, m=m, topk=topk, e_off=0, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=sched.kT, check_route_sig=False,
            )
            check_finalize_args(*fin_args, check_route_sig=False, **fin_kw)

            _launch_route_unchecked(
                topk_ids, views["meta"], m, topk, 0, self.num_experts,
                sched.max_tiles, sched.kT, pdl=self.pdl, route_scratch=views["route_scratch"],
            )
            for proj, y_off in (("gate_proj", 0), ("up_proj", self.inter)):
                for spec, e_b, wire, wire_ptrs, dscale, remap, c_eff in checked_pf[proj]:
                    _launch_prefill_bf16_unchecked(
                        x, wire, dscale, views["meta"], views["y13"],
                        spec=spec, shape_n=self.inter, shape_k=self.hidden, m=m, topk=topk,
                        e_off=0, e_local=e_b, max_tiles=sched.max_tiles, tile_n=sched.tn13,
                        kT=sched.kT, grouped_src=False, eff_copies=c_eff,
                        expert_remap=remap, y_col_offset=y_off, pdl=self.pdl,
                        expert_wire_ptrs=wire_ptrs,
                    )
            _launch_silu_mul_grouped_unchecked(
                views["y13"], views["meta"], views["act_inter"],
                inter=self.inter, m=m, topk=topk, e_off=0, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=sched.kT, clamp_limit=self.clamp_limit, pdl=False,
            )
            for spec, e_b, wire, wire_ptrs, dscale, remap, c_eff in checked_pf["down_proj"]:
                _launch_prefill_bf16_unchecked(
                    views["act_inter"], wire, dscale, views["meta"], views["y2"],
                    spec=spec, shape_n=self.hidden, shape_k=self.inter, m=m, topk=topk,
                    e_off=0, e_local=e_b, max_tiles=sched.max_tiles, tile_n=sched.tn2,
                    kT=sched.kT, grouped_src=True, eff_copies=c_eff,
                    expert_remap=remap, y_col_offset=0, pdl=self.pdl,
                    expert_wire_ptrs=wire_ptrs,
                )
            _launch_finalize_unchecked(*fin_args, pdl=fin_pdl, **fin_kw)
            return

        if not sched.direct:
            check_route_args(
                topk_ids, views["meta"], m, topk, self.num_experts, sched.max_tiles, sched.kT,
                e_off=0, route_scratch=views["route_scratch"],
            )
        meta_arg = None if sched.direct else views["meta"]
        checked_dec: dict[str, list[tuple]] = {}
        dec_specs = (
            (
                "gate_proj", x, views["y13"], 0, views["sp13"], views["sc13"],
                self.inter, self.hidden, sched.tn13, sched.sk13, False, 0.0,
            ),
            (
                "up_proj", x, views["y13"], self.inter, views["sp13"], views["sc13"],
                self.inter, self.hidden, sched.tn13, sched.sk13, False, 0.0,
            ),
            (
                "down_proj", views["y13"], views["y2"], 0, views["sp2"], views["sc2"],
                self.hidden, self.inter, sched.tn2, sched.sk2, True, self.clamp_limit,
            ),
        )
        for proj, x_in, y_buf, y_off, sp_buf, sc_buf, sn, sk, tn, _, amul, _ in dec_specs:
            clist = []
            for fmt_name, e_b, tag in self._proj_meta[proj]:
                spec = get_exact_wire_spec(fmt_name)
                wire = getattr(self, f"{tag}_wire")
                wire_ptrs = getattr(self, f"{tag}_wire_ptrs", None)
                dscale = getattr(self, f"{tag}_dscale")
                remap = getattr(self, f"{tag}_remap")
                if sched.direct:
                    mode_b, tn_b, kt_b, sk_b, cp_b = _resolve_bucket_decode_knobs(
                        proj, fmt_name, e_b, m, topk, tn, sched.mode, sched.kT,
                        sm_count, sm_version, hidden=self.hidden, inter=self.inter,
                        num_experts=self.num_experts,
                    )
                    req_cp = spec.default_p1_copies if cp_b is None else cp_b
                else:
                    mode_b, tn_b, kt_b, sk_b, req_cp = sched.mode, tn, sched.kT, 1, spec.default_p1_copies
                sp_b = sp_buf if sk_b > 1 else None
                sc_b = sc_buf if sk_b > 1 else None
                c_eff, kt_eff, gz = check_decode_args(
                    x_in, wire, dscale, topk_ids, meta_arg, y_buf, sp_b, sc_b,
                    spec=spec, shape_n=sn, shape_k=sk, m=m, topk=topk, e_off=0, e_local=e_b,
                    max_tiles=sched.max_tiles, tile_n=tn_b, mode=mode_b, split_k=sk_b,
                    act_mul=amul, direct=sched.direct, copies=req_cp, kT=kt_b,
                    expert_remap=remap, y_col_offset=y_off, check_route_sig=False,
                    expert_wire_ptrs=wire_ptrs,
                )
                clist.append(
                    (spec, e_b, wire, wire_ptrs, dscale, remap, c_eff, kt_eff, gz, mode_b, tn_b, sk_b, sp_b, sc_b)
                )
            checked_dec[proj] = clist
        check_finalize_args(*fin_args, check_route_sig=False, **fin_kw)

        if not sched.direct:
            _launch_route_unchecked(
                topk_ids, views["meta"], m, topk, 0, self.num_experts,
                sched.max_tiles, sched.kT, pdl=self.pdl, route_scratch=views["route_scratch"],
            )
        for proj, x_in, y_buf, y_off, _, _, sn, sk, _, sk_v, amul, cl in dec_specs:
            for bi, (
                spec, e_b, wire, wire_ptrs, dscale, remap, c_eff, kt_eff, gz, mode_b, tn_b, sk_b, sp_b, sc_b
            ) in enumerate(checked_dec[proj]):
                if proj == "gate_proj":
                    use_pdl = self.pdl and (sk_v == 1 or bi == 0)
                elif proj == "up_proj":
                    use_pdl = self.pdl and (sk_v == 1)
                else:
                    use_pdl = self.pdl and (bi > 0) and (sk_v == 1)
                _launch_p1_decode_unchecked(
                    x_in, wire, dscale, topk_ids, meta_arg, y_buf, sp_b, sc_b,
                    spec=spec, shape_n=sn, shape_k=sk, m=m, topk=topk, e_off=0, e_local=e_b,
                    max_tiles=sched.max_tiles, tile_n=tn_b, mode=mode_b, split_k=sk_b,
                    act_mul=amul, direct=sched.direct, eff_copies=c_eff, eff_kt=kt_eff,
                    grid_z=gz, clamp_limit=cl, expert_remap=remap, y_col_offset=y_off, pdl=use_pdl,
                    expert_wire_ptrs=wire_ptrs,
                )
        _launch_finalize_unchecked(*fin_args, pdl=fin_pdl, **fin_kw)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        outputs: torch.Tensor | None = None,
        workspace: Exl3ExactMoeWorkspace | GgufExactMoeWorkspace | None = None,
    ) -> torch.Tensor:
        _require(
            hidden_states.ndim == 2 and hidden_states.shape[1] == self.hidden,
            f"hidden_states must have shape (M, {self.hidden}), got {tuple(hidden_states.shape)}",
        )
        m = int(hidden_states.shape[0])
        _require(
            topk_ids.ndim == 2 and topk_ids.shape[0] == m and topk_ids.shape[1] >= 1,
            f"topk_ids must have shape ({m}, topk>=1), got {tuple(topk_ids.shape)}",
        )
        topk = int(topk_ids.shape[1])
        _require(
            topk_weights.ndim == 2 and tuple(topk_weights.shape) == (m, topk),
            f"topk_weights shape {tuple(topk_weights.shape)} != ({m}, {topk})",
        )
        if self.family == "exl3":
            _require(
                hidden_states.dtype == self.act_dtype,
                f"hidden_states dtype {hidden_states.dtype} != EXL3 act_dtype {self.act_dtype}",
            )
            x = hidden_states.contiguous()
        else:
            x = hidden_states.to(torch.bfloat16).contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        weights = topk_weights.to(torch.float32).contiguous()

        if outputs is None:
            out = torch.empty((m, self.hidden), dtype=self.act_dtype, device=x.device)
        else:
            _require(
                outputs.is_contiguous()
                and outputs.dtype == self.act_dtype
                and tuple(outputs.shape) == (m, self.hidden),
                f"outputs must be contiguous {self.act_dtype} {(m, self.hidden)}, "
                f"got {tuple(outputs.shape)} {outputs.dtype}",
            )
            out = outputs
        if m == 0:
            return out

        fwd_mutables: list[tuple[str, torch.Tensor | None]] = [("out", out)]
        fwd_all: list[tuple[str, torch.Tensor | None]] = [
            ("hidden_states", hidden_states),
            ("x", x),
            ("topk_ids", ids),
            ("topk_weights", weights),
            ("out", out),
            *[(name, buf) for name, buf in self.named_buffers()],
        ]
        if workspace is not None:
            if self.family == "exl3":
                _require(
                    isinstance(workspace, Exl3ExactMoeWorkspace),
                    f"EXL3 buckets require Exl3ExactMoeWorkspace, got {type(workspace).__name__}",
                )
                _require(
                    workspace.act_dtype == self.act_dtype,
                    f"EXL3 workspace act_dtype {workspace.act_dtype} != {self.act_dtype}",
                )
                _require(
                    not (not self.shared_su13 and workspace.shared_su13),
                    "EXL3 workspace sized for shared_su13=True cannot serve per-expert su",
                )
            else:
                _require(
                    isinstance(workspace, GgufExactMoeWorkspace),
                    f"GGUF buckets require GgufExactMoeWorkspace, got {type(workspace).__name__}",
                )
            fwd_mutables.extend([("ws.scratch", workspace.scratch), ("ws.words", workspace.words)])
            fwd_all.extend([("ws.scratch", workspace.scratch), ("ws.words", workspace.words)])
        _require_disjoint_buffers(fwd_mutables, fwd_all)

        _require(x.is_cuda, "ExactWireBucketedMoe forward requires CUDA tensors")
        info = DeviceInfo(x.device)
        arch = Arch.of(x.device)
        sm_count = int(info.sm_count)
        sm_major = int(arch.sm_major)
        sm_version = int(arch.sm_version)

        pass_cap = max_pass_tokens(topk, self.num_experts)
        if workspace is None:
            if self.family == "exl3":
                ws: Exl3ExactMoeWorkspace | GgufExactMoeWorkspace = Exl3ExactMoeWorkspace.allocate(
                    hidden=self.hidden,
                    inter=self.inter,
                    topk=topk,
                    e_local=self.num_experts,
                    max_tokens=min(m, pass_cap),
                    device=x.device,
                    act_dtype=self.act_dtype,
                    shared_su13=self.shared_su13,
                    direct_max_m=self.direct_max_m,
                    prefill_min_m=self.prefill_min_m,
                )
            else:
                ws = GgufExactMoeWorkspace.allocate(
                    hidden=self.hidden,
                    inter=self.inter,
                    topk=topk,
                    e_local=self.num_experts,
                    max_tokens=min(m, pass_cap),
                    device=x.device,
                    direct_max_m=self.direct_max_m,
                    prefill_min_m=self.prefill_min_m,
                )
        else:
            ws = workspace

        def _dispatch(xm: torch.Tensor, im: torch.Tensor, wm: torch.Tensor, om: torch.Tensor) -> None:
            sched = self._plan_schedule(int(xm.shape[0]), topk, sm_count, sm_major, sm_version=sm_version)
            if self.family == "exl3":
                assert isinstance(ws, Exl3ExactMoeWorkspace)
                self._run_pass_exl3(xm, im, wm, om, ws, sched)
            else:
                assert isinstance(ws, GgufExactMoeWorkspace)
                self._run_pass_gguf(xm, im, wm, om, ws, sched, sm_count, sm_version=sm_version)

        if m <= pass_cap:
            _dispatch(x, ids, weights, out)
        else:
            for start in range(0, m, pass_cap):
                end = min(m, start + pass_cap)
                _dispatch(
                    x[start:end].contiguous(),
                    ids[start:end].contiguous(),
                    weights[start:end].contiguous(),
                    out[start:end],
                )
        return out
