"""Transient scratch and zero-at-rest sync-counter workspaces for GGUF and EXL3 MoE."""

from __future__ import annotations

from typing import Literal

import torch

from ora_vllm.kernels.exact_wire.common import _act_cpp_and_tag, _require
from ora_vllm.kernels.exact_wire.exl3_kernels.specs import (
    MAX_EXL3_SPLIT_K,
    exl3_split_partials_numel,
)
from ora_vllm.kernels.exact_wire.kernels.specs import (
    ROUTE_MULTI_CTAS,
    ROUTE_MULTI_MIN_PAIRS,
    max_tiles_bound,
    meta_ints,
    p1_fin_sync_words,
)
from ora_vllm.kernels.exact_wire.moe.schedule import (
    DEFAULT_DIRECT_MAX_M,
    DEFAULT_EXL3_DIRECT_MAX_M,
    DEFAULT_EXL3_MAX_SPLIT_K_2,
    DEFAULT_EXL3_MAX_SPLIT_K_13,
    DEFAULT_MAX_SPLIT_K_2,
    DEFAULT_MAX_SPLIT_K_13,
    DEFAULT_MODE_HI_MIN_M,
    DEFAULT_PREFILL_MIN_M,
    ExactWireSchedule,
    _Carver,
    max_pass_tokens,
)
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K


def _carve_scratch(
    carver: _Carver,
    *,
    engine: str,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    e_local: int,
    kT: int,
    sk13: int,
    sk2: int,
    max_tiles: int,
    max_slots: int,
    use_multi_route: bool,
    w13_n: int | None = None,
) -> dict[str, torch.Tensor | None]:
    eff_w13_n = (2 * inter) if w13_n is None else int(w13_n)
    pairs = m * topk
    views: dict[str, torch.Tensor | None] = {
        "meta": None,
        "route_scratch": None,
        "y13": None,
        "act_inter": None,
        "y2": None,
        "sp13": None,
        "sp2": None,
    }
    if engine != "option_b":
        views["meta"] = carver.take((meta_ints(max_tiles, pairs, kT),), torch.int32)
        if use_multi_route:
            views["route_scratch"] = carver.take((ROUTE_MULTI_CTAS * e_local,), torch.int32)
    views["y13"] = carver.take((max_slots, eff_w13_n), torch.bfloat16)
    if engine == "prefill_bf16":
        views["act_inter"] = carver.take((max_slots, inter), torch.bfloat16)
    views["y2"] = carver.take((max_slots, hidden), torch.bfloat16)
    if sk13 > 1 and max_slots > 0:
        views["sp13"] = carver.take((sk13 * max_slots * eff_w13_n,), torch.float32)
    if sk2 > 1 and max_slots > 0:
        views["sp2"] = carver.take((sk2 * max_slots * hidden,), torch.float32)
    return views


def _carve_words_for_tile(
    carver: _Carver,
    *,
    hidden: int,
    inter: int,
    topk: int,
    direct_max_m: int,
    tile_n: int,
    w13_n: int | None = None,
) -> dict[str, torch.Tensor | None]:
    """Dedicated zero-at-rest sync buffers for Option B (split_counters & rb_done)."""
    eff_w13_n = (2 * inter) if w13_n is None else int(w13_n)
    max_optb_pairs = max(1, direct_max_m * topk)
    sc13 = carver.take((max_optb_pairs * (eff_w13_n // tile_n),), torch.int32)
    sc2 = carver.take((max_optb_pairs * (hidden // tile_n),), torch.int32)
    rb_done = carver.take((p1_fin_sync_words(max(1, direct_max_m), hidden, tile_n),), torch.int32)
    return {"sc13": sc13, "sc2": sc2, "rb_done": rb_done}


def _carve_words(
    carver: _Carver,
    *,
    hidden: int,
    inter: int,
    topk: int,
    direct_max_m: int,
    w13_n: int | None = None,
) -> dict[str, torch.Tensor | None]:
    """Dedicated zero-at-rest sync buffers for GGUF Option B (sized for min legal ``tile_n = 32``)."""
    return _carve_words_for_tile(
        carver, hidden=hidden, inter=inter, topk=topk, direct_max_m=direct_max_m, tile_n=32, w13_n=w13_n
    )


def _scratch_bytes_for_m(
    m: int,
    *,
    hidden: int,
    inter: int,
    topk: int,
    e_local: int,
    direct_max_m: int,
    mode_hi_min_m: int,
    prefill_min_m: int,
    max_split_k_13: int,
    max_split_k_2: int,
    w13_n: int | None = None,
) -> int:
    if m <= 0:
        return 0
    sk13_cap = min(max_split_k_13, hidden // CHUNK_K)
    sk2_cap = min(max_split_k_2, inter // CHUNK_K)

    # 1. Option B upper bound at min(m, direct_max_m)
    m_optb = min(m, direct_max_m)
    c_optb = _Carver(None)
    _carve_scratch(
        c_optb,
        engine="option_b",
        m=m_optb,
        topk=topk,
        hidden=hidden,
        inter=inter,
        e_local=e_local,
        kT=2,
        sk13=sk13_cap,
        sk2=sk2_cap,
        max_tiles=max(1, m_optb * topk),
        max_slots=m_optb * topk,
        use_multi_route=False,
        w13_n=w13_n,
    )
    need = c_optb.offset

    # 2. Grouped P1 band (direct_max_m < m < prefill_min_m, or pairs > 65535 forcing grouped fallback):
    # evaluate worst-case kT reachable up to m
    if m > direct_max_m or (m * topk) > 65535:
        m_grp = min(m, prefill_min_m - 1)
        if m_grp < mode_hi_min_m:
            kt_list = [2, 8]
        elif m_grp <= 64:
            kt_list = [8]
        elif (m_grp * topk) / max(1, e_local) < 12.0:
            kt_list = [16, 8]
        else:
            kt_list = [32, 16, 8]
        for kt_pt in kt_list:
            mt = max_tiles_bound(m_grp, topk, e_local, kt_pt)
            c_grp = _Carver(None)
            _carve_scratch(
                c_grp,
                engine="p1_grouped",
                m=m_grp,
                topk=topk,
                hidden=hidden,
                inter=inter,
                e_local=e_local,
                kT=kt_pt,
                sk13=1,
                sk2=1,
                max_tiles=mt,
                max_slots=mt * kt_pt,
                use_multi_route=(m_grp * topk) >= ROUTE_MULTI_MIN_PAIRS,
                w13_n=w13_n,
            )
            need = max(need, c_grp.offset)

    # 3. Exact-BF16 prefill band (m >= prefill_min_m): take upper-bound kT across reachable avg_tpe
    if m >= prefill_min_m:
        avg_tpe = (m * topk) / max(1, e_local)
        kt_pf = 16 if avg_tpe < 12.0 else (32 if avg_tpe < 96.0 else 64)
        # Include the max over (kt_pf and its predecessor) so kT step transitions stay strictly monotone.
        kt_list = [kt_pf]
        if kt_pf == 32:
            kt_list.append(16)
        elif kt_pf == 64:
            kt_list.append(32)
        for kt_pt in kt_list:
            mt = max_tiles_bound(m, topk, e_local, kt_pt)
            c_pf = _Carver(None)
            _carve_scratch(
                c_pf,
                engine="prefill_bf16",
                m=m,
                topk=topk,
                hidden=hidden,
                inter=inter,
                e_local=e_local,
                kT=kt_pt,
                sk13=1,
                sk2=1,
                max_tiles=mt,
                max_slots=mt * kt_pt,
                use_multi_route=(m * topk) >= ROUTE_MULTI_MIN_PAIRS,
                w13_n=w13_n,
            )
            need = max(need, c_pf.offset)
    return need


class GgufExactMoeWorkspace:
    """Two-buffer workspace separating transient ``scratch`` from zero-at-rest sync ``words``."""

    def __init__(
        self,
        scratch: torch.Tensor,
        words: torch.Tensor,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        direct_max_m: int = DEFAULT_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> None:
        _require(scratch.dtype == torch.uint8 and scratch.is_contiguous(), "scratch must be contiguous uint8")
        _require(words.dtype == torch.uint8 and words.is_contiguous(), "words must be contiguous uint8")
        _require(scratch.device == words.device, "scratch and words must live on the same device")
        _require(activation in ("silu", "clamped_relu2"), f"unsupported MoE activation {activation!r}")
        if scratch.numel() > 0 and words.numel() > 0:
            s_lo, s_hi = int(scratch.data_ptr()), int(scratch.data_ptr()) + int(scratch.numel())
            w_lo, w_hi = int(words.data_ptr()), int(words.data_ptr()) + int(words.numel())
            _require(s_hi <= w_lo or w_hi <= s_lo, "scratch and zero-at-rest words buffers must be disjoint")
        self.scratch = scratch
        self.words = words
        self.hidden = hidden
        self.inter = inter
        self.topk = topk
        self.e_local = e_local
        self.max_tokens = max_tokens
        self.direct_max_m = direct_max_m
        self.prefill_min_m = prefill_min_m
        self.activation = activation
        self.w13_n = (2 * inter) if activation == "silu" else inter
        self._words_views = _carve_words(
            _Carver(words), hidden=hidden, inter=inter, topk=topk, direct_max_m=direct_max_m, w13_n=self.w13_n
        )

    @classmethod
    def nbytes(
        cls,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        direct_max_m: int = DEFAULT_DIRECT_MAX_M,
        mode_hi_min_m: int = DEFAULT_MODE_HI_MIN_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        max_split_k_13: int = DEFAULT_MAX_SPLIT_K_13,
        max_split_k_2: int = DEFAULT_MAX_SPLIT_K_2,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> tuple[int, int]:
        """Monotone ``(scratch_bytes, zero_at_rest_words_bytes)`` sizing for calls up to ``max_tokens``."""
        _require(activation in ("silu", "clamped_relu2"), f"unsupported MoE activation {activation!r}")
        _require(
            hidden > 0 and hidden % CHUNK_K == 0 and inter > 0 and inter % CHUNK_K == 0,
            f"exact_wire requires hidden, inter multiples of {CHUNK_K}, got ({hidden}, {inter})",
        )
        w13_n = (2 * inter) if activation == "silu" else inter
        m_cap = max_pass_tokens(topk, e_local)
        m_eff = min(max(0, int(max_tokens)), m_cap)

        # Evaluate at m_eff plus any regime boundaries <= m_eff so nbytes(m) is strictly monotone in m.
        probe_points = [m_eff]
        for b in (direct_max_m, 65535 // max(1, topk), mode_hi_min_m - 1, 64, prefill_min_m - 1):
            if 0 < b < m_eff:
                probe_points.append(b)
        scratch_bytes = max(
            _scratch_bytes_for_m(
                mp,
                hidden=hidden,
                inter=inter,
                topk=topk,
                e_local=e_local,
                direct_max_m=direct_max_m,
                mode_hi_min_m=mode_hi_min_m,
                prefill_min_m=prefill_min_m,
                max_split_k_13=max_split_k_13,
                max_split_k_2=max_split_k_2,
                w13_n=w13_n,
            )
            for mp in probe_points
        )

        c_words = _Carver(None)
        _carve_words(c_words, hidden=hidden, inter=inter, topk=topk, direct_max_m=direct_max_m, w13_n=w13_n)
        return scratch_bytes, c_words.offset

    @classmethod
    def over(
        cls,
        scratch: torch.Tensor,
        words: torch.Tensor,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        direct_max_m: int = DEFAULT_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> "GgufExactMoeWorkspace":
        need_s, need_w = cls.nbytes(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )
        _require(int(scratch.numel()) >= need_s, f"scratch too small: {int(scratch.numel())} < {need_s}")
        _require(int(words.numel()) >= need_w, f"words too small: {int(words.numel())} < {need_w}")
        return cls(
            scratch,
            words,
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )

    @classmethod
    def allocate(
        cls,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        device: torch.device | str,
        direct_max_m: int = DEFAULT_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> "GgufExactMoeWorkspace":
        need_s, need_w = cls.nbytes(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )
        dev = torch.device(device)
        scratch = torch.empty((need_s,), dtype=torch.uint8, device=dev)
        words = torch.zeros((need_w,), dtype=torch.uint8, device=dev)
        return cls(
            scratch,
            words,
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )

    def bind(self, sched: ExactWireSchedule) -> dict[str, torch.Tensor | None]:
        """Carve aligned, disjoint buffer views for ``sched``."""
        _require(
            sched.hidden == self.hidden
            and sched.inter == self.inter
            and sched.topk == self.topk
            and sched.e_local == self.e_local
            and sched.w13_n <= self.w13_n,
            "schedule dimensions do not match workspace",
        )
        views = _carve_scratch(
            _Carver(self.scratch),
            engine=sched.engine,
            m=sched.m,
            topk=sched.topk,
            hidden=sched.hidden,
            inter=sched.inter,
            e_local=sched.e_local,
            kT=sched.kT,
            sk13=sched.sk13,
            sk2=sched.sk2,
            max_tiles=sched.max_tiles,
            max_slots=sched.max_slots,
            use_multi_route=sched.use_multi_route,
            w13_n=sched.w13_n,
        )
        views["sc13"] = self._words_views["sc13"] if sched.sk13 > 1 else None
        views["sc2"] = self._words_views["sc2"] if sched.sk2 > 1 else None
        views["rb_done"] = self._words_views["rb_done"] if sched.fuse_finalize else None
        return views


def _carve_exl3_scratch(
    carver: _Carver,
    *,
    engine: str,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    e_local: int,
    kT: int,
    sk13: int,
    sk2: int,
    max_tiles: int,
    max_slots: int,
    use_multi_route: bool,
    act_dtype: torch.dtype,
    shared_su13: bool,
    pre_had: bool = False,
    w13_n: int | None = None,
) -> dict[str, torch.Tensor | None]:
    eff_w13_n = (2 * inter) if w13_n is None else int(w13_n)
    pairs = m * topk
    views: dict[str, torch.Tensor | None] = {
        "meta": None,
        "route_scratch": None,
        "xh13": None,
        "xh13_pow2": None,
        "xh2": None,
        "xh2_pow2": None,
        "y13": None,
        "y2": None,
        "sp13": None,
        "sp2": None,
    }
    if engine != "option_b":
        views["meta"] = carver.take((meta_ints(max_tiles, pairs, kT),), torch.int32)
        if use_multi_route:
            views["route_scratch"] = carver.take((ROUTE_MULTI_CTAS * e_local,), torch.int32)
    views["y13"] = carver.take((max_slots, eff_w13_n), act_dtype)
    views["y2"] = carver.take((max_slots, hidden), act_dtype)
    if engine == "prefill_exl3" or (engine == "p1_grouped" and pre_had):
        xh13_rows = m if shared_su13 else max_slots
        views["xh13"] = carver.take((xh13_rows, hidden), torch.float16)
        views["xh2"] = carver.take((max_slots, inter), torch.float16)
        if engine == "p1_grouped":
            views["xh13_pow2"] = carver.take((xh13_rows, hidden // CHUNK_K), torch.float32)
            views["xh2_pow2"] = carver.take((max_slots, inter // CHUNK_K), torch.float32)
        else:
            views["xh13_pow2"] = carver.take((xh13_rows,), torch.float32)
            views["xh2_pow2"] = carver.take((max_slots,), torch.float32)
    if sk13 > 1 and max_slots > 0:
        views["sp13"] = carver.take((exl3_split_partials_numel(sk13, max_slots, eff_w13_n),), torch.float32)
    if sk2 > 1 and max_slots > 0:
        views["sp2"] = carver.take((exl3_split_partials_numel(sk2, max_slots, hidden),), torch.float32)
    return views


def _carve_exl3_words(
    carver: _Carver,
    *,
    hidden: int,
    inter: int,
    topk: int,
    direct_max_m: int,
    w13_n: int | None = None,
) -> dict[str, torch.Tensor | None]:
    """Dedicated zero-at-rest sync buffers for EXL3 Option B (``tile_n=128``)."""
    return _carve_words_for_tile(
        carver, hidden=hidden, inter=inter, topk=topk, direct_max_m=direct_max_m, tile_n=128, w13_n=w13_n
    )


def _exl3_scratch_bytes_for_m(
    m: int,
    *,
    hidden: int,
    inter: int,
    topk: int,
    e_local: int,
    direct_max_m: int,
    prefill_min_m: int,
    max_split_k_13: int,
    max_split_k_2: int,
    act_dtype: torch.dtype,
    shared_su13: bool,
    w13_n: int | None = None,
) -> int:
    if m <= 0:
        return 0
    eff_w13_n = (2 * inter) if w13_n is None else int(w13_n)
    # Scheduled Option B split-K uses 256-K chunks (CHUNK_K), matching plan_exl3_schedule;
    # standalone launch_exl3_decode(direct=True) accepts 128-K splits up to min(MAX_EXL3_SPLIT_K, K // 128).
    sk13_cap = min(max_split_k_13, MAX_EXL3_SPLIT_K, hidden // CHUNK_K)
    sk2_cap = min(max_split_k_2, MAX_EXL3_SPLIT_K, inter // CHUNK_K)

    # 1. Option B upper bound at min(m, direct_max_m) (includes deferred scale tail in sp13/sp2).
    m_optb = min(m, direct_max_m)
    c_optb = _Carver(None)
    _carve_exl3_scratch(
        c_optb,
        engine="option_b",
        m=m_optb,
        topk=topk,
        hidden=hidden,
        inter=inter,
        e_local=e_local,
        kT=8,
        sk13=sk13_cap,
        sk2=sk2_cap,
        max_tiles=max(1, m_optb * topk),
        max_slots=m_optb * topk,
        use_multi_route=False,
        act_dtype=act_dtype,
        shared_su13=shared_su13,
        w13_n=eff_w13_n,
    )
    need = c_optb.offset

    # 2. Grouped P1 band (direct_max_m < m < prefill_min_m, or pairs > 65535 forcing grouped fallback)
    if m > direct_max_m or (m * topk) > 65535:
        m_grp = min(m, prefill_min_m - 1)
        if m_grp <= 64:
            kt_list = [8]
        elif (m_grp * topk) / max(1, e_local) < 12.0:
            kt_list = [16, 8]
        else:
            kt_list = [32, 16, 8]
        for kt_pt in kt_list:
            mt = max_tiles_bound(m_grp, topk, e_local, kt_pt)
            c_grp = _Carver(None)
            _carve_exl3_scratch(
                c_grp,
                engine="p1_grouped",
                m=m_grp,
                topk=topk,
                hidden=hidden,
                inter=inter,
                e_local=e_local,
                kT=kt_pt,
                sk13=1,
                sk2=1,
                max_tiles=mt,
                max_slots=mt * kt_pt,
                use_multi_route=(m_grp * topk) >= ROUTE_MULTI_MIN_PAIRS,
                act_dtype=act_dtype,
                shared_su13=shared_su13,
                pre_had=True,
                w13_n=eff_w13_n,
            )
            need = max(need, c_grp.offset)

    # 3. EXL3 FP16-MMA prefill band (m >= prefill_min_m)
    if m >= prefill_min_m:
        avg_tpe = (m * topk) / max(1, e_local)
        kt_pf = 16 if avg_tpe < 12.0 else (32 if avg_tpe < 96.0 else 64)
        kt_list = [kt_pf]
        if kt_pf == 32:
            kt_list.append(16)
        elif kt_pf == 64:
            kt_list.extend([32, 16])
        for kt_pt in kt_list:
            mt = max_tiles_bound(m, topk, e_local, kt_pt)
            c_pf = _Carver(None)
            _carve_exl3_scratch(
                c_pf,
                engine="prefill_exl3",
                m=m,
                topk=topk,
                hidden=hidden,
                inter=inter,
                e_local=e_local,
                kT=kt_pt,
                sk13=1,
                sk2=1,
                max_tiles=mt,
                max_slots=mt * kt_pt,
                use_multi_route=(m * topk) >= ROUTE_MULTI_MIN_PAIRS,
                act_dtype=act_dtype,
                shared_su13=shared_su13,
                w13_n=eff_w13_n,
            )
            need = max(need, c_pf.offset)
    return need


class Exl3ExactMoeWorkspace:
    """Two-buffer workspace for EXL3 exact_wire MoE separating transient ``scratch`` and sync ``words``."""

    def __init__(
        self,
        scratch: torch.Tensor,
        words: torch.Tensor,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        act_dtype: torch.dtype = torch.float16,
        shared_su13: bool = False,
        direct_max_m: int = DEFAULT_EXL3_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> None:
        _act_cpp_and_tag(act_dtype)
        _require(
            activation in ("silu", "clamped_relu2"),
            f"unsupported EXL3 workspace activation {activation!r}",
        )
        _require(scratch.dtype == torch.uint8 and scratch.is_contiguous(), "scratch must be contiguous uint8")
        _require(words.dtype == torch.uint8 and words.is_contiguous(), "words must be contiguous uint8")
        _require(scratch.device == words.device, "scratch and words must live on the same device")
        if scratch.numel() > 0 and words.numel() > 0:
            s_lo, s_hi = int(scratch.data_ptr()), int(scratch.data_ptr()) + int(scratch.numel())
            w_lo, w_hi = int(words.data_ptr()), int(words.data_ptr()) + int(words.numel())
            _require(s_hi <= w_lo or w_hi <= s_lo, "scratch and zero-at-rest words buffers must be disjoint")
        self.scratch = scratch
        self.words = words
        self.hidden = hidden
        self.inter = inter
        self.topk = topk
        self.e_local = e_local
        self.max_tokens = max_tokens
        self.act_dtype = act_dtype
        self.shared_su13 = bool(shared_su13)
        self.direct_max_m = direct_max_m
        self.prefill_min_m = prefill_min_m
        self.activation: Literal["silu", "clamped_relu2"] = activation
        self.w13_n = (2 * inter) if activation == "silu" else inter
        self._words_views = _carve_exl3_words(
            _Carver(words), hidden=hidden, inter=inter, topk=topk, direct_max_m=direct_max_m, w13_n=self.w13_n
        )

    @classmethod
    def nbytes(
        cls,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        act_dtype: torch.dtype = torch.float16,
        shared_su13: bool = False,
        direct_max_m: int = DEFAULT_EXL3_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        max_split_k_13: int = DEFAULT_EXL3_MAX_SPLIT_K_13,
        max_split_k_2: int = DEFAULT_EXL3_MAX_SPLIT_K_2,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> tuple[int, int]:
        """Monotone ``(scratch_bytes, zero_at_rest_words_bytes)`` sizing for calls up to ``max_tokens``."""
        _act_cpp_and_tag(act_dtype)
        _require(
            activation in ("silu", "clamped_relu2"),
            f"unsupported EXL3 workspace activation {activation!r}",
        )
        _require(
            hidden > 0 and hidden % CHUNK_K == 0 and inter > 0 and inter % CHUNK_K == 0,
            f"EXL3 exact_wire requires hidden, inter multiples of {CHUNK_K}, got ({hidden}, {inter})",
        )
        w13_n = (2 * inter) if activation == "silu" else inter
        m_cap = max_pass_tokens(topk, e_local)
        m_eff = min(max(0, int(max_tokens)), m_cap)

        probe_points = [m_eff]
        for b in (direct_max_m, 65535 // max(1, topk), 64, prefill_min_m - 1):
            if 0 < b < m_eff:
                probe_points.append(b)
        scratch_bytes = max(
            _exl3_scratch_bytes_for_m(
                mp,
                hidden=hidden,
                inter=inter,
                topk=topk,
                e_local=e_local,
                direct_max_m=direct_max_m,
                prefill_min_m=prefill_min_m,
                max_split_k_13=max_split_k_13,
                max_split_k_2=max_split_k_2,
                act_dtype=act_dtype,
                shared_su13=shared_su13,
                w13_n=w13_n,
            )
            for mp in probe_points
        )

        c_words = _Carver(None)
        _carve_exl3_words(
            c_words, hidden=hidden, inter=inter, topk=topk, direct_max_m=direct_max_m, w13_n=w13_n
        )
        return scratch_bytes, c_words.offset

    @classmethod
    def over(
        cls,
        scratch: torch.Tensor,
        words: torch.Tensor,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        act_dtype: torch.dtype = torch.float16,
        shared_su13: bool = False,
        direct_max_m: int = DEFAULT_EXL3_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> "Exl3ExactMoeWorkspace":
        need_s, need_w = cls.nbytes(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            act_dtype=act_dtype,
            shared_su13=shared_su13,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )
        _require(int(scratch.numel()) >= need_s, f"scratch too small: {int(scratch.numel())} < {need_s}")
        _require(int(words.numel()) >= need_w, f"words too small: {int(words.numel())} < {need_w}")
        return cls(
            scratch,
            words,
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            act_dtype=act_dtype,
            shared_su13=shared_su13,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )

    @classmethod
    def allocate(
        cls,
        *,
        hidden: int,
        inter: int,
        topk: int,
        e_local: int,
        max_tokens: int,
        device: torch.device | str,
        act_dtype: torch.dtype = torch.float16,
        shared_su13: bool = False,
        direct_max_m: int = DEFAULT_EXL3_DIRECT_MAX_M,
        prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
        activation: Literal["silu", "clamped_relu2"] = "silu",
    ) -> "Exl3ExactMoeWorkspace":
        need_s, need_w = cls.nbytes(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            act_dtype=act_dtype,
            shared_su13=shared_su13,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )
        dev = torch.device(device)
        scratch = torch.empty((need_s,), dtype=torch.uint8, device=dev)
        words = torch.zeros((need_w,), dtype=torch.uint8, device=dev)
        return cls(
            scratch,
            words,
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=max_tokens,
            act_dtype=act_dtype,
            shared_su13=shared_su13,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )

    def bind(
        self,
        sched: ExactWireSchedule,
        *,
        shared_su13: bool | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Carve aligned, disjoint buffer views for ``sched``."""
        _require(
            sched.hidden == self.hidden
            and sched.inter == self.inter
            and sched.topk == self.topk
            and sched.e_local == self.e_local
            and sched.activation == self.activation,
            "schedule dimensions or activation do not match EXL3 workspace",
        )
        eff_shared = self.shared_su13 if shared_su13 is None else bool(shared_su13)
        views = _carve_exl3_scratch(
            _Carver(self.scratch),
            engine=sched.engine,
            m=sched.m,
            topk=sched.topk,
            hidden=sched.hidden,
            inter=sched.inter,
            e_local=sched.e_local,
            kT=sched.kT,
            sk13=sched.sk13,
            sk2=sched.sk2,
            max_tiles=sched.max_tiles,
            max_slots=sched.max_slots,
            use_multi_route=sched.use_multi_route,
            act_dtype=self.act_dtype,
            shared_su13=eff_shared,
            pre_had=sched.pre_had,
            w13_n=sched.w13_n,
        )
        views["sc13"] = self._words_views["sc13"] if sched.sk13 > 1 else None
        views["sc2"] = self._words_views["sc2"] if sched.sk2 > 1 else None
        views["rb_done"] = self._words_views["rb_done"] if sched.fuse_finalize else None
        return views
