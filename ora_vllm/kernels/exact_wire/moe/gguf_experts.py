"""Uniform GGUF exact_wire MoE experts module."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import torch
from humming.device import DeviceInfo

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.common import (
    MAX_ROUTE_EXPERTS,
    KernelSpec,
    _require,
    _require_disjoint_buffers,
)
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
from ora_vllm.kernels.exact_wire.moe.schedule import (
    DEFAULT_DIRECT_MAX_M,
    DEFAULT_PREFILL_MIN_M,
    ExactWireSchedule,
    max_pass_tokens,
)
from ora_vllm.kernels.exact_wire.moe.specs import moe_kernel_specs
from ora_vllm.kernels.exact_wire.moe.split_wire import (
    _encode_format_sig,
    _guard_uva_load_state_dict,
    _has_uva_buffer,
    _refresh_split_wire_ptrs,
    _validate_and_build_split_wire,
    _validate_format_sig_state_dict,
    _validate_split_state_dict,
)
from ora_vllm.kernels.exact_wire.moe.tuned import resolve_schedule
from ora_vllm.kernels.exact_wire.moe.workspace import GgufExactMoeWorkspace
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    ROWS,
    get_exact_wire_spec,
    prewarm_format_tables,
)


class GgufExactMoeExperts(torch.nn.Module):
    """Sole resident weight holder & forward dispatcher for a GGUF exact_wire MoE layer."""

    def __init__(
        self,
        *,
        fmt_13: str,
        fmt_2: str,
        wire13: torch.Tensor,
        dscale13: torch.Tensor | None,
        wire2: torch.Tensor,
        dscale2: torch.Tensor | None,
        hidden: int,
        inter: int,
        num_experts: int,
        wire13_uva: torch.Tensor | None = None,
        wire13_gpu_experts: Sequence[int] | None = None,
        wire2_uva: torch.Tensor | None = None,
        wire2_gpu_experts: Sequence[int] | None = None,
        global_experts: int | None = None,
        e_off: int = 0,
        clamp_limit: float = 0.0,
        direct_max_m: int = DEFAULT_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        pdl: bool = True,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> None:
        super().__init__()
        sp13 = get_exact_wire_spec(fmt_13)
        sp2 = get_exact_wire_spec(fmt_2)
        _require(activation in ("silu", "clamped_relu2"), f"unsupported MoE activation {activation!r}")
        if activation == "clamped_relu2":
            _require(
                math.isfinite(clamp_limit) and clamp_limit > 0.0,
                f"clamped_relu2 requires a finite clamp_limit > 0, got {clamp_limit}",
            )
        _require(
            1 <= num_experts <= MAX_ROUTE_EXPERTS,
            f"num_experts={num_experts} out of [1, {MAX_ROUTE_EXPERTS}]",
        )
        _require(
            hidden > 0 and hidden % CHUNK_K == 0 and inter > 0 and inter % CHUNK_K == 0,
            f"exact_wire requires hidden, inter multiples of {CHUNK_K}, got ({hidden}, {inter})",
        )
        w13_n = (2 * inter) if activation == "silu" else inter
        _require(w13_n % ROWS == 0, f"w13_n={w13_n} must be a multiple of {ROWS}")
        w13_gpu_buf, w13_ptrs = _validate_and_build_split_wire(
            wire13, wire13_uva, wire13_gpu_experts, num_experts, (w13_n // ROWS, hidden // CHUNK_K, sp13.words * ROWS), "wire13"
        )
        w2_gpu_buf, w2_ptrs = _validate_and_build_split_wire(
            wire2, wire2_uva, wire2_gpu_experts, num_experts, (hidden // ROWS, inter // CHUNK_K, sp2.words * ROWS), "wire2"
        )
        _require(wire13.device == wire2.device, "wire13 and wire2 must be on the same device")
        if sp13.has_dscale:
            exp_ds13 = (num_experts, w13_n // ROWS, hidden // CHUNK_K, ROWS)
            _require(
                dscale13 is not None
                and dscale13.is_contiguous()
                and dscale13.dtype == torch.float16
                and tuple(dscale13.shape) == exp_ds13
                and dscale13.device == wire13.device,
                f"dscale13 invalid for {sp13.name}",
            )
        else:
            _require(dscale13 is None, f"{sp13.name} must not have dscale13")
        if sp2.has_dscale:
            exp_ds2 = (num_experts, hidden // ROWS, inter // CHUNK_K, ROWS)
            _require(
                dscale2 is not None
                and dscale2.is_contiguous()
                and dscale2.dtype == torch.float16
                and tuple(dscale2.shape) == exp_ds2
                and dscale2.device == wire2.device,
                f"dscale2 invalid for {sp2.name}",
            )
        else:
            _require(dscale2 is None, f"{sp2.name} must not have dscale2")

        self.fmt_13 = sp13.name
        self.fmt_2 = sp2.name
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.activation: Literal["silu", "clamped_relu2"] = activation
        self.w13_n = int(w13_n)
        self.act_kind = 1 if activation == "silu" else 2
        self.num_experts = int(num_experts)
        self.global_experts = int(num_experts if global_experts is None else global_experts)
        self.e_off = int(e_off)
        self.clamp_limit = float(clamp_limit)
        self.direct_max_m = int(direct_max_m)
        self.prefill_min_m = int(prefill_min_m)
        self.pdl = bool(pdl)

        self.register_buffer("wire13", wire13)
        self.register_buffer("wire13_uva", wire13_uva)
        self.register_buffer("wire13_gpu_experts", w13_gpu_buf)
        self.register_buffer("wire13_ptrs", w13_ptrs, persistent=False)
        self.register_buffer("dscale13", dscale13)
        self.register_buffer("wire2", wire2)
        self.register_buffer("wire2_uva", wire2_uva)
        self.register_buffer("wire2_gpu_experts", w2_gpu_buf)
        self.register_buffer("wire2_ptrs", w2_ptrs, persistent=False)
        self.register_buffer("dscale2", dscale2)
        self.register_buffer(
            "_ora_format_sig",
            _encode_format_sig(
                {
                    "family": "gguf",
                    "fmt_13": self.fmt_13,
                    "fmt_2": self.fmt_2,
                    "activation": self.activation,
                    "has_ds13": dscale13 is not None,
                    "has_ds2": dscale2 is not None,
                },
                wire13.device,
            ),
        )

    def _rebuild_split_ptrs(self, *, force: bool = False) -> None:
        if self.wire13_uva is not None and self.wire13_gpu_experts is not None:
            new_p13 = _refresh_split_wire_ptrs(
                self.wire13_ptrs, self.wire13, self.wire13_uva, self.wire13_gpu_experts,
                self.num_experts, force=force,
            )
            if new_p13 is not self.wire13_ptrs:
                self.register_buffer("wire13_ptrs", new_p13, persistent=False)
        if self.wire2_uva is not None and self.wire2_gpu_experts is not None:
            new_p2 = _refresh_split_wire_ptrs(
                self.wire2_ptrs, self.wire2, self.wire2_uva, self.wire2_gpu_experts,
                self.num_experts, force=force,
            )
            if new_p2 is not self.wire2_ptrs:
                self.register_buffer("wire2_ptrs", new_p2, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        self._rebuild_split_ptrs(force=False)
        return res

    def __deepcopy__(self, memo: dict[int, Any]):
        if _has_uva_buffer(self):
            raise RuntimeError("copy.deepcopy is not supported on UVA-offloaded GgufExactMoeExperts")
        cls = self.__class__
        dup = cls.__new__(cls)
        memo[id(self)] = dup
        for k, v in self.__dict__.items():
            setattr(dup, k, copy.deepcopy(v, memo))
        dup._rebuild_split_ptrs(force=True)
        return dup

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
        _validate_format_sig_state_dict(state_dict, prefix, self._ora_format_sig, "GgufExactMoeExperts")
        _validate_split_state_dict(
            state_dict,
            prefix,
            (("wire13", self.wire13_gpu_experts), ("wire2", self.wire2_gpu_experts)),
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

    def prewarm_tables(self, device: torch.device | str | None = None) -> None:
        """Eagerly allocate and synchronize required device LUTs before CUDA graph capture."""
        dev = self.wire13.device if device is None else torch.device(device)
        prewarm_format_tables((self.fmt_13, self.fmt_2), dev)

    def _plan_schedule(
        self, m: int, topk: int, sm_count: int, sm_major: int, sm_version: int | None = None
    ) -> ExactWireSchedule:
        return resolve_schedule(
            m=m,
            topk=topk,
            hidden=self.hidden,
            inter=self.inter,
            e_local=self.num_experts,
            fmt_13=self.fmt_13,
            fmt_2=self.fmt_2,
            sm_count=sm_count,
            sm_major=sm_major,
            sm_version=sm_version,
            direct_max_m=self.direct_max_m,
            prefill_min_m=self.prefill_min_m,
            activation=self.activation,
        )

    @property
    def kernel_shape(self) -> tuple[object, ...]:
        """What selects the kernels of this layer: layers of equal shape launch equal kernels."""
        return (
            "gguf", self.fmt_13, self.fmt_2, self.hidden, self.inter, self.num_experts,
            self.direct_max_m, self.prefill_min_m, self.activation,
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

    def _run_pass(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        ws: GgufExactMoeWorkspace,
        sm_count: int,
        sm_major: int,
        *,
        sm_version: int | None = None,
        schedule: ExactWireSchedule | None = None,
    ) -> None:
        m, topk = int(x.shape[0]), int(topk_ids.shape[1])
        if m == 0:
            return
        sched = (
            self._plan_schedule(m, topk, sm_count, sm_major, sm_version=sm_version)
            if schedule is None
            else schedule
        )
        views = ws.bind(sched)
        sp13 = get_exact_wire_spec(self.fmt_13)
        sp2 = get_exact_wire_spec(self.fmt_2)

        if sched.engine == "prefill_bf16":
            req_cp13 = sp13.default_p1_copies if sched.cp13 is None else sched.cp13
            req_cp2 = sp2.default_p1_copies if sched.cp2 is None else sched.cp2
            check_route_args(
                topk_ids, views["meta"], m, topk, self.num_experts, sched.max_tiles, sched.kT,
                e_off=self.e_off, route_scratch=views["route_scratch"],
            )
            c13 = check_prefill_args(
                x, self.wire13, self.dscale13, views["meta"], views["y13"],
                spec=sp13, shape_n=self.w13_n, shape_k=self.hidden, m=m, topk=topk,
                e_off=self.e_off, e_local=self.num_experts, max_tiles=sched.max_tiles,
                tile_n=sched.tn13, kT=sched.kT, grouped_src=False, copies=req_cp13,
                check_route_sig=False, expert_wire_ptrs=self.wire13_ptrs,
            )
            check_silu_mul_grouped_args(
                views["y13"], views["meta"], views["act_inter"],
                inter=self.inter, m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=sched.kT, check_route_sig=False,
                act_kind=self.act_kind,
            )
            c2 = check_prefill_args(
                views["act_inter"], self.wire2, self.dscale2, views["meta"], views["y2"],
                spec=sp2, shape_n=self.hidden, shape_k=self.inter, m=m, topk=topk,
                e_off=self.e_off, e_local=self.num_experts, max_tiles=sched.max_tiles,
                tile_n=sched.tn2, kT=sched.kT, grouped_src=True, copies=req_cp2,
                check_route_sig=False, expert_wire_ptrs=self.wire2_ptrs,
            )
            check_finalize_args(
                views["y2"], topk_weights, topk_ids, views["meta"], out,
                hidden=self.hidden, m=m, topk=topk, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=sched.kT, e_off=self.e_off,
                check_route_sig=False,
            )
            _launch_route_unchecked(
                topk_ids, views["meta"], m, topk, self.e_off, self.num_experts,
                sched.max_tiles, sched.kT, pdl=self.pdl, route_scratch=views["route_scratch"],
            )
            _launch_prefill_bf16_unchecked(
                x, self.wire13, self.dscale13, views["meta"], views["y13"],
                spec=sp13, shape_n=self.w13_n, shape_k=self.hidden,
                m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts, max_tiles=sched.max_tiles,
                tile_n=sched.tn13, kT=sched.kT, grouped_src=False, eff_copies=c13, pdl=self.pdl,
                expert_wire_ptrs=self.wire13_ptrs,
            )
            _launch_silu_mul_grouped_unchecked(
                views["y13"], views["meta"], views["act_inter"],
                inter=self.inter, m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=sched.kT, clamp_limit=self.clamp_limit, pdl=self.pdl,
                act_kind=self.act_kind,
            )
            _launch_prefill_bf16_unchecked(
                views["act_inter"], self.wire2, self.dscale2, views["meta"], views["y2"],
                spec=sp2, shape_n=self.hidden, shape_k=self.inter,
                m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts, max_tiles=sched.max_tiles,
                tile_n=sched.tn2, kT=sched.kT, grouped_src=True, eff_copies=c2, pdl=self.pdl,
                expert_wire_ptrs=self.wire2_ptrs,
            )
            _launch_finalize_unchecked(
                views["y2"], topk_weights, topk_ids, views["meta"], out,
                hidden=self.hidden, m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=sched.kT, pdl=self.pdl,
            )
            return

        # Option B (direct + fuse_finalize) or Grouped P1: validate all launches once before emitting work.
        if not sched.direct:
            check_route_args(
                topk_ids, views["meta"], m, topk, self.num_experts, sched.max_tiles, sched.kT,
                e_off=self.e_off, route_scratch=views["route_scratch"],
            )
        req_cp13 = sp13.default_p1_copies if sched.cp13 is None else sched.cp13
        req_cp2 = sp2.default_p1_copies if sched.cp2 is None else sched.cp2
        c13, kt13, gz13 = check_decode_args(
            x, self.wire13, self.dscale13, topk_ids, views["meta"], views["y13"],
            views["sp13"], views["sc13"],
            spec=sp13, shape_n=self.w13_n, shape_k=self.hidden, m=m, topk=topk,
            e_off=self.e_off, e_local=self.num_experts, max_tiles=sched.max_tiles,
            tile_n=sched.tn13, mode=sched.eff_mode_13, split_k=sched.sk13,
            act_mul=False, direct=sched.direct, copies=req_cp13, kT=sched.eff_kt_13,
            check_route_sig=False, act_kind=0, expert_wire_ptrs=self.wire13_ptrs,
        )
        c2, kt2, gz2 = check_decode_args(
            views["y13"], self.wire2, self.dscale2, topk_ids, views["meta"], views["y2"],
            views["sp2"], views["sc2"],
            spec=sp2, shape_n=self.hidden, shape_k=self.inter, m=m, topk=topk,
            e_off=self.e_off, e_local=self.num_experts, max_tiles=sched.max_tiles,
            tile_n=sched.tn2, mode=sched.eff_mode_2, split_k=sched.sk2,
            act_mul=(self.act_kind == 1), direct=sched.direct, copies=req_cp2, kT=sched.eff_kt_2,
            topk_weights=topk_weights if sched.fuse_finalize else None,
            rb_done=views["rb_done"],
            out=out if sched.fuse_finalize else None,
            fuse_finalize=sched.fuse_finalize,
            check_route_sig=False, act_kind=self.act_kind, clamp_limit=self.clamp_limit,
            expert_wire_ptrs=self.wire2_ptrs,
        )
        if not sched.fuse_finalize:
            check_finalize_args(
                views["y2"], topk_weights, topk_ids, views["meta"], out,
                hidden=self.hidden, m=m, topk=topk, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=0 if sched.direct else sched.kT, e_off=self.e_off,
                check_route_sig=False,
            )

        if not sched.direct:
            _launch_route_unchecked(
                topk_ids, views["meta"], m, topk, self.e_off, self.num_experts,
                sched.max_tiles, sched.kT, pdl=self.pdl, route_scratch=views["route_scratch"],
            )
        _launch_p1_decode_unchecked(
            x, self.wire13, self.dscale13, topk_ids, views["meta"], views["y13"],
            views["sp13"], views["sc13"],
            spec=sp13, shape_n=self.w13_n, shape_k=self.hidden,
            m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts,
            max_tiles=sched.max_tiles, tile_n=sched.tn13, mode=sched.eff_mode_13,
            split_k=sched.sk13, act_mul=False, direct=sched.direct,
            eff_copies=c13, eff_kt=kt13, grid_z=gz13, clamp_limit=0.0, pdl=self.pdl,
            act_kind=0, expert_wire_ptrs=self.wire13_ptrs,
        )
        _launch_p1_decode_unchecked(
            views["y13"], self.wire2, self.dscale2, topk_ids, views["meta"], views["y2"],
            views["sp2"], views["sc2"],
            spec=sp2, shape_n=self.hidden, shape_k=self.inter,
            m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts,
            max_tiles=sched.max_tiles, tile_n=sched.tn2, mode=sched.eff_mode_2,
            split_k=sched.sk2, act_mul=(self.act_kind == 1), direct=sched.direct,
            eff_copies=c2, eff_kt=kt2, grid_z=gz2, clamp_limit=self.clamp_limit,
            topk_weights=topk_weights if sched.fuse_finalize else None,
            rb_done=views["rb_done"],
            out=out if sched.fuse_finalize else None,
            fuse_finalize=sched.fuse_finalize,
            pdl=self.pdl, act_kind=self.act_kind, expert_wire_ptrs=self.wire2_ptrs,
        )
        if not sched.fuse_finalize:
            _launch_finalize_unchecked(
                views["y2"], topk_weights, topk_ids, views["meta"], out,
                hidden=self.hidden, m=m, topk=topk, e_off=self.e_off, e_local=self.num_experts,
                max_tiles=sched.max_tiles, kT=0 if sched.direct else sched.kT, pdl=self.pdl,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        outputs: torch.Tensor | None = None,
        workspace: GgufExactMoeWorkspace | None = None,
        schedule: ExactWireSchedule | None = None,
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
        x = hidden_states.to(torch.bfloat16).contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        weights = topk_weights.to(torch.float32).contiguous()
        if outputs is None:
            out = torch.empty((m, self.hidden), dtype=torch.bfloat16, device=x.device)
        else:
            _require(
                outputs.is_contiguous()
                and outputs.dtype == torch.bfloat16
                and tuple(outputs.shape) == (m, self.hidden),
                f"outputs must be contiguous bf16 {(m, self.hidden)}, "
                f"got {tuple(outputs.shape)} {outputs.dtype}",
            )
            out = outputs
        if m == 0:
            return out

        # Whole-forward storage-overlap check across all mutable buffers and inputs/weights/workspace.
        fwd_mutables: list[tuple[str, torch.Tensor | None]] = [("out", out)]
        fwd_all: list[tuple[str, torch.Tensor | None]] = [
            ("hidden_states", hidden_states),
            ("x", x),
            ("wire13", self.wire13),
            ("wire13_uva", self.wire13_uva),
            ("wire13_ptrs", self.wire13_ptrs),
            ("dscale13", self.dscale13),
            ("wire2", self.wire2),
            ("wire2_uva", self.wire2_uva),
            ("wire2_ptrs", self.wire2_ptrs),
            ("dscale2", self.dscale2),
            ("topk_ids", ids),
            ("topk_weights", weights),
            ("out", out),
        ]
        if workspace is not None:
            fwd_mutables.extend([("ws.scratch", workspace.scratch), ("ws.words", workspace.words)])
            fwd_all.extend([("ws.scratch", workspace.scratch), ("ws.words", workspace.words)])
        _require_disjoint_buffers(fwd_mutables, fwd_all)

        _require(x.is_cuda, "GgufExactMoeExperts forward requires CUDA tensors")
        info = DeviceInfo(x.device)
        arch = Arch.of(x.device)
        sm_count = int(info.sm_count)
        sm_major = int(arch.sm_major)
        sm_version = int(arch.sm_version)

        pass_cap = max_pass_tokens(topk, self.num_experts)
        ws = (
            GgufExactMoeWorkspace.allocate(
                hidden=self.hidden,
                inter=self.inter,
                topk=topk,
                e_local=self.num_experts,
                max_tokens=min(m, pass_cap),
                device=x.device,
                direct_max_m=self.direct_max_m,
                prefill_min_m=self.prefill_min_m,
                activation=self.activation,
            )
            if workspace is None
            else workspace
        )
        if m <= pass_cap:
            self._run_pass(
                x, ids, weights, out, ws, sm_count, sm_major,
                sm_version=sm_version, schedule=schedule,
            )
        else:
            for start in range(0, m, pass_cap):
                end = min(m, start + pass_cap)
                self._run_pass(
                    x[start:end].contiguous(),
                    ids[start:end].contiguous(),
                    weights[start:end].contiguous(),
                    out[start:end],
                    ws,
                    sm_count,
                    sm_major,
                    sm_version=sm_version,
                )
        return out
