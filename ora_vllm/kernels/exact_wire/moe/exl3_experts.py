"""Uniform EXL3 exact_wire MoE experts module."""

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
    _act_cpp_and_tag,
    _require,
    _require_disjoint_buffers,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.launch import (
    _launch_exl3_decode_unchecked,
    _launch_exl3_had128_in_unchecked,
    _launch_exl3_prefill_unchecked,
    check_exl3_decode_args,
    check_exl3_had128_in_args,
    check_exl3_prefill_args,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.specs import _validate_aux_vec
from ora_vllm.kernels.exact_wire.kernels.routing import (
    _launch_finalize_unchecked,
    _launch_route_unchecked,
    check_finalize_args,
    check_route_args,
)
from ora_vllm.kernels.exact_wire.moe.schedule import (
    DEFAULT_EXL3_DIRECT_MAX_M,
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
from ora_vllm.kernels.exact_wire.moe.tuned import resolve_exl3_schedule
from ora_vllm.kernels.exact_wire.moe.workspace import Exl3ExactMoeWorkspace
from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, ROWS


class Exl3ExactMoeExperts(torch.nn.Module):
    """Sole resident weight holder & forward dispatcher for an 11-rate EXL3 exact_wire MoE layer."""

    def __init__(
        self,
        *,
        fmt_13: str,
        fmt_2: str,
        wire13: torch.Tensor,
        su13: torch.Tensor | None,
        sv13: torch.Tensor | None,
        wire2: torch.Tensor,
        su2: torch.Tensor | None,
        sv2: torch.Tensor | None,
        hidden: int,
        inter: int,
        num_experts: int,
        wire13_uva: torch.Tensor | None = None,
        wire13_gpu_experts: Sequence[int] | None = None,
        wire2_uva: torch.Tensor | None = None,
        wire2_gpu_experts: Sequence[int] | None = None,
        act_dtype: torch.dtype = torch.float16,
        global_experts: int | None = None,
        e_off: int = 0,
        clamp_limit: float = 0.0,
        direct_max_m: int = DEFAULT_EXL3_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        pdl: bool = True,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> None:
        super().__init__()
        sp13 = resolve_exl3_spec(fmt_13)
        sp2 = resolve_exl3_spec(fmt_2)
        _act_cpp_and_tag(act_dtype)
        _require(
            activation in ("silu", "clamped_relu2"),
            f"unsupported EXL3 activation {activation!r}; expected 'silu' or 'clamped_relu2'",
        )
        if activation == "clamped_relu2":
            _require(
                math.isfinite(float(clamp_limit)) and float(clamp_limit) > 0.0,
                f"EXL3 clamped_relu2 requires finite clamp_limit > 0, got {clamp_limit}",
            )
        w13_n = (2 * inter) if activation == "silu" else inter
        _require(
            1 <= num_experts <= MAX_ROUTE_EXPERTS,
            f"num_experts={num_experts} out of [1, {MAX_ROUTE_EXPERTS}]",
        )
        _require(
            hidden > 0 and hidden % CHUNK_K == 0 and inter > 0 and inter % CHUNK_K == 0,
            f"EXL3 exact_wire requires hidden, inter multiples of {CHUNK_K}, got ({hidden}, {inter})",
        )
        _require(w13_n % ROWS == 0, f"w13_n={w13_n} must be a multiple of {ROWS}")
        w13_gpu_buf, w13_ptrs = _validate_and_build_split_wire(
            wire13, wire13_uva, wire13_gpu_experts, num_experts, (w13_n // ROWS, hidden // CHUNK_K, sp13.words * ROWS), "wire13"
        )
        w2_gpu_buf, w2_ptrs = _validate_and_build_split_wire(
            wire2, wire2_uva, wire2_gpu_experts, num_experts, (hidden // ROWS, inter // CHUNK_K, sp2.words * ROWS), "wire2"
        )
        _require(wire13.device == wire2.device, "wire13 and wire2 must be on the same device")
        _validate_aux_vec(su13, "su13", num_experts, hidden, expected_device=wire13.device)
        _validate_aux_vec(sv13, "sv13", num_experts, w13_n, expected_device=wire13.device)
        _validate_aux_vec(su2, "su2", num_experts, inter, expected_device=wire13.device)
        _validate_aux_vec(sv2, "sv2", num_experts, hidden, expected_device=wire13.device)

        self.fmt_13 = sp13.name
        self.fmt_2 = sp2.name
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.w13_n = int(w13_n)
        self.activation: Literal["silu", "clamped_relu2"] = activation
        self.act_kind = 1 if activation == "silu" else 2
        self.num_experts = int(num_experts)
        self.act_dtype = act_dtype
        self.shared_su13 = su13 is None or su13.ndim == 1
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
        self.register_buffer("su13", su13)
        self.register_buffer("sv13", sv13)
        self.register_buffer("wire2", wire2)
        self.register_buffer("wire2_uva", wire2_uva)
        self.register_buffer("wire2_gpu_experts", w2_gpu_buf)
        self.register_buffer("wire2_ptrs", w2_ptrs, persistent=False)
        self.register_buffer("su2", su2)
        self.register_buffer("sv2", sv2)
        self.register_buffer(
            "_ora_format_sig",
            _encode_format_sig(
                {
                    "family": "exl3",
                    "fmt_13": self.fmt_13,
                    "fmt_2": self.fmt_2,
                    "activation": self.activation,
                    "act_dtype": str(self.act_dtype),
                    "has_su13": su13 is not None,
                    "has_sv13": sv13 is not None,
                    "has_su2": su2 is not None,
                    "has_sv2": sv2 is not None,
                },
                wire13.device,
            ),
        )

    def prewarm_tables(self, device: torch.device | str | None = None) -> None:
        """No-op for procedural EXL3 codebooks (matches GGUF / bucketed MoE interface)."""
        del device
        return None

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
            raise RuntimeError("copy.deepcopy is not supported on UVA-offloaded Exl3ExactMoeExperts")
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
        _validate_format_sig_state_dict(state_dict, prefix, self._ora_format_sig, "Exl3ExactMoeExperts")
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

    def _plan_schedule(
        self, m: int, topk: int, sm_count: int, sm_major: int, sm_version: int | None = None
    ) -> ExactWireSchedule:
        return resolve_exl3_schedule(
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
            act_dtype=self.act_dtype,
            shared_su13=self.shared_su13,
            direct_max_m=self.direct_max_m,
            prefill_min_m=self.prefill_min_m,
            activation=self.activation,
        )

    @property
    def kernel_shape(self) -> tuple[object, ...]:
        """What selects the kernels of this layer: layers of equal shape launch equal kernels."""
        return (
            "exl3", self.fmt_13, self.fmt_2, self.hidden, self.inter, self.num_experts,
            self.direct_max_m, self.prefill_min_m, self.act_dtype, self.shared_su13, self.activation,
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
        ws: Exl3ExactMoeWorkspace,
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
        views = ws.bind(sched, shared_su13=self.shared_su13)
        sp13 = resolve_exl3_spec(self.fmt_13)
        sp2 = resolve_exl3_spec(self.fmt_2)

        common_meta = dict(
            m=m,
            topk=topk,
            e_off=self.e_off,
            e_local=self.num_experts,
            max_tiles=sched.max_tiles,
            kT=sched.kT,
        )

        def _check_route() -> None:
            check_route_args(
                topk_ids,
                views["meta"],
                m,
                topk,
                self.num_experts,
                sched.max_tiles,
                sched.kT,
                e_off=self.e_off,
                route_scratch=views["route_scratch"],
            )

        def _launch_route() -> None:
            _launch_route_unchecked(
                topk_ids,
                views["meta"],
                m,
                topk,
                self.e_off,
                self.num_experts,
                sched.max_tiles,
                sched.kT,
                pdl=self.pdl,
                route_scratch=views["route_scratch"],
            )

        if sched.engine == "prefill_exl3" or (sched.engine == "p1_grouped" and sched.pre_had):
            is_grouped_p1 = sched.engine == "p1_grouped"
            grouped_w13_in = not self.shared_su13
            had13_args = (x, views["meta"] if grouped_w13_in else None, views["xh13"], views["xh13_pow2"])
            had13_kw = dict(
                shape_k=self.hidden, act_kind=0, grouped=grouped_w13_in,
                per_chunk=is_grouped_p1, **common_meta,
            )
            had2_args = (views["y13"], views["meta"], views["xh2"], views["xh2_pow2"])
            had2_kw = dict(
                shape_k=self.inter, act_kind=self.act_kind, grouped=True,
                per_chunk=is_grouped_p1, **common_meta,
            )
            fin_args = (views["y2"], topk_weights, topk_ids, views["meta"], out)
            fin_kw = dict(hidden=self.hidden, act_dtype=self.act_dtype, **common_meta)

            # Validate ALL stages before launching ANY kernel.
            _check_route()
            aux_in13 = check_exl3_had128_in_args(
                had13_args[0], self.su13, *had13_args[1:], clamp_limit=0.0, check_route_sig=False, **had13_kw
            )
            aux_in2 = check_exl3_had128_in_args(
                had2_args[0], self.su2, *had2_args[1:], clamp_limit=self.clamp_limit, check_route_sig=False, **had2_kw
            )
            if is_grouped_p1:
                dec13_tail = (topk_ids, views["meta"], views["y13"], views["sp13"], views["sc13"])
                dec13_kw = dict(
                    spec=sp13, shape_n=self.w13_n, shape_k=self.hidden,
                    tile_n=sched.tn13, split_k=sched.sk13,
                    act_kind=0, direct=False, pre_had=True, **common_meta,
                )
                dec2_tail = (topk_ids, views["meta"], views["y2"], views["sp2"], views["sc2"])
                dec2_kw = dict(
                    spec=sp2, shape_n=self.hidden, shape_k=self.inter,
                    tile_n=sched.tn2, split_k=sched.sk2,
                    act_kind=0, direct=False, pre_had=True, **common_meta,
                )
                act_aux13, out_aux13, gz13 = check_exl3_decode_args(
                    views["xh13"], self.wire13, None, self.sv13, *dec13_tail,
                    xh_pow2=views["xh13_pow2"], grouped_src=grouped_w13_in,
                    check_route_sig=False, expert_wire_ptrs=self.wire13_ptrs, **dec13_kw,
                )
                act_aux2, out_aux2, gz2 = check_exl3_decode_args(
                    views["xh2"], self.wire2, None, self.sv2, *dec2_tail,
                    xh_pow2=views["xh2_pow2"], grouped_src=True,
                    check_route_sig=False, expert_wire_ptrs=self.wire2_ptrs, **dec2_kw,
                )
            else:
                pf13_args = (views["xh13"], views["xh13_pow2"], self.wire13, views["meta"], views["y13"])
                pf13_kw = dict(
                    spec=sp13, shape_n=self.w13_n, shape_k=self.hidden,
                    tile_n=sched.tn13, grouped_src=grouped_w13_in, **common_meta,
                )
                pf2_args = (views["xh2"], views["xh2_pow2"], self.wire2, views["meta"], views["y2"])
                pf2_kw = dict(
                    spec=sp2, shape_n=self.hidden, shape_k=self.inter,
                    tile_n=sched.tn2, grouped_src=True, **common_meta,
                )
                aux_out13 = check_exl3_prefill_args(
                    *pf13_args[:3], self.sv13, *pf13_args[3:], check_route_sig=False,
                    expert_wire_ptrs=self.wire13_ptrs, **pf13_kw,
                )
                aux_out2 = check_exl3_prefill_args(
                    *pf2_args[:3], self.sv2, *pf2_args[3:], check_route_sig=False,
                    expert_wire_ptrs=self.wire2_ptrs, **pf2_kw,
                )
            check_finalize_args(*fin_args, check_route_sig=False, **fin_kw)

            _launch_route()
            _launch_exl3_had128_in_unchecked(
                had13_args[0], aux_in13, *had13_args[1:], clamp_limit=0.0, pdl=self.pdl, **had13_kw
            )
            if is_grouped_p1:
                _launch_exl3_decode_unchecked(
                    views["xh13"], self.wire13, act_aux13, out_aux13, *dec13_tail,
                    grid_z=gz13, clamp_limit=0.0, pdl=self.pdl,
                    expert_wire_ptrs=self.wire13_ptrs, **dec13_kw,
                )
            else:
                _launch_exl3_prefill_unchecked(
                    *pf13_args[:3], aux_out13, *pf13_args[3:], pdl=self.pdl,
                    expert_wire_ptrs=self.wire13_ptrs, **pf13_kw,
                )
            _launch_exl3_had128_in_unchecked(
                had2_args[0], aux_in2, *had2_args[1:],
                clamp_limit=self.clamp_limit, pdl=self.pdl, **had2_kw,
            )
            if is_grouped_p1:
                _launch_exl3_decode_unchecked(
                    views["xh2"], self.wire2, act_aux2, out_aux2, *dec2_tail,
                    grid_z=gz2, clamp_limit=0.0, pdl=self.pdl,
                    expert_wire_ptrs=self.wire2_ptrs, **dec2_kw,
                )
            else:
                _launch_exl3_prefill_unchecked(
                    *pf2_args[:3], aux_out2, *pf2_args[3:], pdl=self.pdl,
                    expert_wire_ptrs=self.wire2_ptrs, **pf2_kw,
                )
            _launch_finalize_unchecked(*fin_args, pdl=self.pdl, **fin_kw)
            return

        if sched.engine == "p1_grouped":
            # 4-launch in-tile grouped P1 (m < 16 or rate >= 4 bpw): avoids +2 had128_in launches.
            dec13_tail = (topk_ids, views["meta"], views["y13"], views["sp13"], views["sc13"])
            dec13_kw = dict(
                spec=sp13, shape_n=self.w13_n, shape_k=self.hidden,
                tile_n=sched.tn13, split_k=sched.sk13,
                act_kind=0, direct=False, pre_had=False, **common_meta,
            )
            dec2_tail = (topk_ids, views["meta"], views["y2"], views["sp2"], views["sc2"])
            dec2_kw = dict(
                spec=sp2, shape_n=self.hidden, shape_k=self.inter,
                tile_n=sched.tn2, split_k=sched.sk2,
                act_kind=self.act_kind, direct=False, pre_had=False, **common_meta,
            )
            fin_args = (views["y2"], topk_weights, topk_ids, views["meta"], out)
            fin_kw = dict(hidden=self.hidden, act_dtype=self.act_dtype, **common_meta)

            _check_route()
            act_aux13, out_aux13, gz13 = check_exl3_decode_args(
                x, self.wire13, self.su13, self.sv13, *dec13_tail, clamp_limit=0.0,
                check_route_sig=False, expert_wire_ptrs=self.wire13_ptrs, **dec13_kw,
            )
            act_aux2, out_aux2, gz2 = check_exl3_decode_args(
                views["y13"], self.wire2, self.su2, self.sv2, *dec2_tail, clamp_limit=self.clamp_limit,
                check_route_sig=False, expert_wire_ptrs=self.wire2_ptrs, **dec2_kw,
            )
            check_finalize_args(*fin_args, check_route_sig=False, **fin_kw)

            _launch_route()
            _launch_exl3_decode_unchecked(
                x, self.wire13, act_aux13, out_aux13, *dec13_tail,
                grid_z=gz13, clamp_limit=0.0, pdl=self.pdl,
                expert_wire_ptrs=self.wire13_ptrs, **dec13_kw,
            )
            _launch_exl3_decode_unchecked(
                views["y13"], self.wire2, act_aux2, out_aux2, *dec2_tail,
                grid_z=gz2, clamp_limit=self.clamp_limit, pdl=self.pdl,
                expert_wire_ptrs=self.wire2_ptrs, **dec2_kw,
            )
            _launch_finalize_unchecked(*fin_args, pdl=self.pdl, **fin_kw)
            return

        # Option B: 2-launch direct decode (w13 -> fused activation+w2+finalize; w2 runs pdl=False
        # to avoid SM occupancy contention with w13's mainloop while w13 preserves upstream PDL).
        _require(
            sched.engine == "option_b" and sched.direct and sched.fuse_finalize,
            f"unexpected EXL3 schedule {sched}",
        )
        dec13_tail = (topk_ids, None, views["y13"], views["sp13"], views["sc13"])
        dec13_kw = dict(
            spec=sp13, shape_n=self.w13_n, shape_k=self.hidden,
            tile_n=sched.tn13, split_k=sched.sk13,
            act_kind=0, direct=True, **common_meta,
        )
        dec2_tail = (topk_ids, None, views["y2"], views["sp2"], views["sc2"])
        dec2_kw = dict(
            spec=sp2, shape_n=self.hidden, shape_k=self.inter,
            tile_n=sched.tn2, split_k=sched.sk2,
            act_kind=self.act_kind, direct=True,
            topk_weights=topk_weights,
            rb_done=views["rb_done"],
            out=out,
            fuse_finalize=True,
            **common_meta,
        )

        # Validate ALL stages before launching ANY kernel.
        act_aux13, out_aux13, gz13 = check_exl3_decode_args(
            x, self.wire13, self.su13, self.sv13, *dec13_tail, clamp_limit=0.0,
            check_route_sig=False, expert_wire_ptrs=self.wire13_ptrs, **dec13_kw,
        )
        act_aux2, out_aux2, gz2 = check_exl3_decode_args(
            views["y13"], self.wire2, self.su2, self.sv2, *dec2_tail, clamp_limit=self.clamp_limit,
            check_route_sig=False, expert_wire_ptrs=self.wire2_ptrs, **dec2_kw,
        )

        _launch_exl3_decode_unchecked(
            x, self.wire13, act_aux13, out_aux13, *dec13_tail,
            grid_z=gz13, clamp_limit=0.0, pdl=self.pdl,
            expert_wire_ptrs=self.wire13_ptrs, **dec13_kw,
        )
        _launch_exl3_decode_unchecked(
            views["y13"], self.wire2, act_aux2, out_aux2, *dec2_tail,
            grid_z=gz2, clamp_limit=self.clamp_limit, pdl=False,
            expert_wire_ptrs=self.wire2_ptrs, **dec2_kw,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        outputs: torch.Tensor | None = None,
        workspace: Exl3ExactMoeWorkspace | None = None,
        schedule: ExactWireSchedule | None = None,
    ) -> torch.Tensor:
        _require(
            hidden_states.ndim == 2 and hidden_states.shape[1] == self.hidden,
            f"hidden_states must have shape (M, {self.hidden}), got {tuple(hidden_states.shape)}",
        )
        _require(
            hidden_states.dtype == self.act_dtype,
            f"hidden_states dtype {hidden_states.dtype} != EXL3 act_dtype {self.act_dtype}",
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
        if workspace is not None:
            _require(
                workspace.act_dtype == self.act_dtype,
                f"EXL3 workspace act_dtype {workspace.act_dtype} != experts act_dtype {self.act_dtype}",
            )
            _require(
                workspace.activation == self.activation,
                f"EXL3 workspace activation {workspace.activation!r} != experts activation {self.activation!r}",
            )
            _require(
                not (not self.shared_su13 and workspace.shared_su13),
                "EXL3 workspace sized for shared_su13=True cannot serve per-expert su13",
            )
        x = hidden_states.contiguous()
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
            ("wire13", self.wire13),
            ("wire13_uva", self.wire13_uva),
            ("wire13_ptrs", self.wire13_ptrs),
            ("su13", self.su13),
            ("sv13", self.sv13),
            ("wire2", self.wire2),
            ("wire2_uva", self.wire2_uva),
            ("wire2_ptrs", self.wire2_ptrs),
            ("su2", self.su2),
            ("sv2", self.sv2),
            ("topk_ids", ids),
            ("topk_weights", weights),
            ("out", out),
        ]
        if workspace is not None:
            fwd_mutables.extend([("ws.scratch", workspace.scratch), ("ws.words", workspace.words)])
            fwd_all.extend([("ws.scratch", workspace.scratch), ("ws.words", workspace.words)])
        _require_disjoint_buffers(fwd_mutables, fwd_all)

        _require(x.is_cuda, "Exl3ExactMoeExperts forward requires CUDA tensors")
        info = DeviceInfo(x.device)
        arch = Arch.of(x.device)
        sm_count = int(info.sm_count)
        sm_major = int(arch.sm_major)
        sm_version = int(arch.sm_version)

        pass_cap = max_pass_tokens(topk, self.num_experts)
        ws = (
            Exl3ExactMoeWorkspace.allocate(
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
