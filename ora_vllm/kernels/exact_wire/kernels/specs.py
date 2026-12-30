"""KernelSpec definitions, SMEM sizing, and split-K heuristics for GGUF exact_wire MoE."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import torch

from ora_vllm.kernels.exact_wire.common import (
    KernelSpec,
    _act_cpp_and_tag,
    _act_dtype_from_tag,
    _csrc_include,
    _ExactWireKernelBase,
    _require,
    _trait_static_asserts,
    _validate_copies,
)
from ora_vllm.kernels.formats.gguf.exact_wire import (
    FormatWireSpec,
    get_exact_wire_spec,
)

MAX_ROUTE_PAIRS = 131072
META_HEAD = 6  # [0]=num_tiles, [1]=max_tiles, [2]=pairs, [3]=kT, [4]=e_off, [5]=e_local
ROUTE_MULTI_CTAS = 32
ROUTE_MULTI_MIN_PAIRS = 8192
P1_FIN_SYNC_STRIDE = 16

VALID_MODE0_KTS = (8, 16, 32, 64)
VALID_ROUTE_KTS = (2, 8, 16, 32, 64)
FINALIZE_SMALL_M_MAX_TOKENS = 64
VALID_PREFILL_BF16_KTS = (16, 32, 64)

_ROUTE_FUNC_NAMES: dict[str, str] = {
    "single": "sm120_moe_route",
    "hist": "sm120_moe_route_p1_hist",
    "scan": "sm120_moe_route_p2_scan",
    "scatter": "sm120_moe_route_p3_scatter",
}


def table_smem_bytes(spec: FormatWireSpec, copies: int) -> int:
    if not spec.needs_table or copies == 0:
        return 0
    return spec.table_bytes_per_copy * copies


def max_tiles_bound(m: int, topk: int, e_local: int, kT: int) -> int:
    pairs = m * topk
    return min(pairs, e_local + (pairs - 1) // kT) if pairs > 0 else 1


def meta_ints(max_tiles: int, pairs: int, kT: int) -> int:
    """Required int32 element count for the shard-bound grouped route ``meta`` buffer."""
    return META_HEAD + 2 * max_tiles + pairs + max_tiles * kT


def p1_fin_sync_words(m: int, shape_n: int, tile_n: int) -> int:
    _require(
        m >= 0 and shape_n > 0 and tile_n > 0 and shape_n % tile_n == 0,
        f"bad p1_fin_sync_words args m={m}, shape_n={shape_n}, tile_n={tile_n}",
    )
    return P1_FIN_SYNC_STRIDE * m * (shape_n // tile_n)


def balanced_split_k(k_chunks: int, desired_sk: int, max_sk: int) -> int:
    """Choose the smallest split-K <= ``min(k_chunks, max_sk)`` achieving the same max K-chunks
    per CTA as ``min(desired_sk, k_chunks, max_sk)``: ``ceil(k_chunks / ceil(k_chunks / target))``.

    Examples:
      - ``k_chunks=26 (K=6656), desired=16`` -> ``per_cta=2, sk=13`` (exact 2 chunks/CTA, 0 waste)
      - ``k_chunks=9 (K=2304), desired=4`` -> ``per_cta=3, sk=3`` (exact 3 chunks/CTA)
      - ``k_chunks=3 (K=768), desired=2`` -> ``per_cta=2, sk=2``; balanced divisors are 1 and 3
    """
    cap = min(int(k_chunks), int(max_sk))
    if desired_sk <= 1 or cap <= 1:
        return 1
    target = min(int(desired_sk), cap)
    per_cta = (int(k_chunks) + target - 1) // target
    sk = (int(k_chunks) + per_cta - 1) // per_cta
    return max(1, min(sk, cap))


def choose_p1_split_k(
    base_ctas: int,
    k_chunks: int,
    sm_count: int,
    *,
    target_waves: float = 2.0,
    max_sk: int = 4,
) -> int:
    """Runtime ``sm_count``-parameterized split-K selector (zero hardcoded SM counts)."""
    if base_ctas <= 0 or k_chunks <= 1 or sm_count <= 0:
        return 1
    target_ctas = int(round(target_waves * float(sm_count)))
    sk = 1
    while sk * 2 <= max_sk and sk * 2 <= k_chunks and base_ctas * sk < target_ctas:
        sk *= 2
    return sk


def choose_moe_decode_split_k(
    base_ctas: int,
    k_chunks: int,
    sm_count: int,
    *,
    occ: int = 4,
    bpw: float = 2.0,
    has_lut: bool = False,
    max_sk: int = 16,
) -> int:
    """Cross-architecture wave-balanced Option B MoE decode split-K selector.

    Evaluates balanced candidates from :func:`balanced_split_k` against a wave-quantized makespan
    model combining busiest-SM occupancy (``occ`` CTAs/SM), exact chunk-divisor balance, per-wave
    LUT/prologue startup, and L2-resident split-K partial reduction.
    """
    cap = min(int(k_chunks), int(max_sk))
    if base_ctas <= 0 or cap <= 1 or sm_count <= 0 or occ <= 0:
        return 1
    wave_slots = occ * sm_count
    cta_wave_fixed = 0.12 if has_lut else 0.06
    lone_pen = 0.45
    l2_reduce = 0.03 / max(float(bpw), 1.0)
    # Fixed atomic-reduction startup in K-chunk units prevents splitting very short K (e.g. K=512..768).
    atomic_fixed = 0.35

    def _cost(sk: int) -> float:
        total_ctas = base_ctas * sk
        q = (k_chunks + sk - 1) // sk
        c = (total_ctas + sm_count - 1) // sm_count
        full_w, rem = divmod(c, occ)
        tail_w = (float(rem) + lone_pen * float(occ - rem)) / float(occ) if rem else 0.0
        eff_waves = float(full_w) + tail_w
        avg_waves = float(total_ctas) / float(wave_slots)
        work = float(q) * (0.60 * eff_waves + 0.40 * avg_waves)
        if sk > 1:
            base_waves = float(base_ctas) / float(wave_slots)
            work += cta_wave_fixed * eff_waves + atomic_fixed * max(1.0, base_waves) + l2_reduce * float(sk) * max(1.0, base_waves)
        return work

    best_sk = 1
    best_cost = _cost(1)
    seen = {1}
    for cand in range(2, cap + 1):
        sk = balanced_split_k(k_chunks, cand, cap)
        if sk in seen:
            continue
        seen.add(sk)
        cost = _cost(sk)
        if cost < best_cost:
            best_cost = cost
            best_sk = sk
    return best_sk


@dataclasses.dataclass(kw_only=True)
class ExactWireRouteKernel(_ExactWireKernelBase):
    """Compact grouped MoE router (single-CTA ``sm120_moe_route`` or 3-pass multi-CTA)."""

    name: ClassVar[str] = "sm120_moe_route"
    pass_kind: str = "single"  # "single" | "hist" | "scan" | "scatter"
    kT: int = 0
    multi_ctas: int = ROUTE_MULTI_CTAS

    def init_kernel(self) -> None:
        _require(self.pass_kind in _ROUTE_FUNC_NAMES, f"unknown route pass_kind {self.pass_kind!r}")
        _require(self.multi_ctas >= 1, f"multi_ctas must be >= 1, got {self.multi_ctas}")
        fn = _ROUTE_FUNC_NAMES[self.pass_kind]
        self.name = fn  # type: ignore[misc]
        self.dynamic_smem = 0
        self.code = f"{_csrc_include('common.cuh')}\nusing sm120_unified::{fn};\n"
        if self.pass_kind in ("single", "scan"):
            _require(self.kT in VALID_ROUTE_KTS, f"kT must be in {VALID_ROUTE_KTS}, got {self.kT}")
            self.kernel_expr = f"{fn}<{self.kT}u>"
        else:
            _require(
                self.kT == 0,
                f"route pass_kind={self.pass_kind!r} does not depend on kT (got {self.kT})",
            )
            self.kernel_expr = f"{fn}<{self.multi_ctas}u>"
        self.prepare()


def route_kernel_specs(kT: int, *, multi: bool) -> list[KernelSpec]:
    """Router kernels in launch order: hist, scan, scatter when ``multi``, else the single-CTA router."""
    if multi:
        return [
            (ExactWireRouteKernel, {"pass_kind": "hist"}),
            (ExactWireRouteKernel, {"pass_kind": "scan", "kT": kT}),
            (ExactWireRouteKernel, {"pass_kind": "scatter"}),
        ]
    return [(ExactWireRouteKernel, {"pass_kind": "single", "kT": kT})]


@dataclasses.dataclass(kw_only=True)
class ExactWireDecodeKernel(_ExactWireKernelBase):
    """Format-agnostic P1 / Option-B MoE decode kernel (``p1_moe_decode_kernel``)."""

    name: ClassVar[str] = "p1_moe_decode_kernel"
    fmt_name: str
    shape_n: int
    shape_k: int
    tile_n: int
    kT: int
    mode: int
    split_k: int
    copies: int
    act_mul: bool
    direct: bool
    fuse_finalize: bool = False
    act_kind: int = -1

    def init_kernel(self) -> None:
        spec = get_exact_wire_spec(self.fmt_name)
        eff_act_kind = (1 if self.act_mul else 0) if self.act_kind < 0 else int(self.act_kind)
        _require(eff_act_kind in (0, 1, 2), f"act_kind must be 0, 1, or 2, got {eff_act_kind}")
        has_act = eff_act_kind != 0
        _require(self.mode in (0, 2), f"mode must be 0 or 2, got {self.mode}")
        valid_tn = (32, 64, 128, 256) if self.mode == 0 else (32, 64, 128)
        _require(self.tile_n in valid_tn, f"tile_n={self.tile_n} invalid for mode={self.mode}")
        _require(
            self.shape_n > 0 and self.shape_n % 128 == 0 and self.shape_n % self.tile_n == 0,
            f"bad shape_n={self.shape_n}, tile_n={self.tile_n}",
        )
        _require(self.shape_k > 0 and self.shape_k % 256 == 0, f"bad shape_k={self.shape_k}")
        _require(1 <= self.split_k <= self.shape_k // 256, f"bad split_k={self.split_k}")
        if self.mode == 0:
            _require(self.kT in VALID_MODE0_KTS, f"Mode 0 kT must be in {VALID_MODE0_KTS}, got {self.kT}")
        else:
            _require(self.kT == 2, f"Mode 2 requires kT=2, got {self.kT}")
        if self.fuse_finalize:
            _require(
                self.direct and has_act,
                "fuse_finalize requires direct=True and an active w2 prologue",
            )
        eff_copies = _validate_copies(spec, self.copies)
        self.effective_copies = eff_copies
        self.dynamic_smem = table_smem_bytes(spec, eff_copies)
        warps = (self.tile_n // 32) if self.mode == 2 else (self.tile_n // 16)
        self.block_threads = warps * 32
        self.code = (
            f"{_csrc_include('p1_engine.cuh')}\n"
            f"{_csrc_include(spec.trait_header)}\n"
            f"{_trait_static_asserts(spec)}"
            "using sm120_unified::p1_moe_decode_kernel;\n"
        )
        if eff_act_kind in (0, 1):
            self.kernel_expr = (
                f"p1_moe_decode_kernel<sm120_unified::{spec.cpp_trait}, "
                f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, {self.mode}u, "
                f"{self.split_k}u, {eff_copies}u, "
                f"{'true' if eff_act_kind == 1 else 'false'}, "
                f"{'true' if self.direct else 'false'}, "
                f"{'true' if self.fuse_finalize else 'false'}>"
            )
        else:
            self.kernel_expr = (
                f"p1_moe_decode_kernel<sm120_unified::{spec.cpp_trait}, "
                f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, {self.mode}u, "
                f"{self.split_k}u, {eff_copies}u, false, "
                f"{'true' if self.direct else 'false'}, "
                f"{'true' if self.fuse_finalize else 'false'}, "
                f"__nv_bfloat16, const void *, const void *, false, {eff_act_kind}u>"
            )
        self.prepare()


def decode_kernel_spec(
    fmt_name: str,
    *,
    shape_n: int,
    shape_k: int,
    tile_n: int,
    kT: int,
    mode: int,
    split_k: int,
    act_mul: bool,
    direct: bool,
    fuse_finalize: bool = False,
    copies: int | None = None,
    act_kind: int = -1,
) -> KernelSpec:
    """Grouped P1 / Option-B decode kernel; ``copies=None`` takes the format's default LUT copies."""
    spec = get_exact_wire_spec(fmt_name)
    eff_act_kind = (1 if act_mul else 0) if act_kind < 0 else int(act_kind)
    return ExactWireDecodeKernel, {
        "fmt_name": spec.name,
        "shape_n": shape_n,
        "shape_k": shape_k,
        "tile_n": tile_n,
        "kT": kT,
        "mode": mode,
        "split_k": split_k,
        "copies": _validate_copies(spec, spec.default_p1_copies if copies is None else copies),
        "act_mul": eff_act_kind == 1,
        "direct": direct,
        "fuse_finalize": fuse_finalize,
        "act_kind": eff_act_kind,
    }


@dataclasses.dataclass(kw_only=True)
class ExactWirePrefillKernel(_ExactWireKernelBase):
    """Format-agnostic exact single-rounded BF16 grouped MoE prefill kernel (SM80+)."""

    name: ClassVar[str] = "p1_prefill_bf16_kernel"
    fmt_name: str
    shape_n: int
    shape_k: int
    tile_n: int
    kT: int
    grouped_src: bool
    copies: int = 0
    warps_m: int = 1
    warps_n: int = 8

    def init_kernel(self) -> None:
        spec = get_exact_wire_spec(self.fmt_name)
        _require(self.sm_version >= 80, f"ExactWirePrefillKernel requires SM80+, got sm_{self.sm_version}")
        _require(self.tile_n in (128, 256), f"prefill tile_n must be 128 or 256, got {self.tile_n}")
        _require(
            self.shape_n > 0
            and self.shape_n % self.tile_n == 0
            and self.shape_k > 0
            and self.shape_k % 256 == 0,
            f"bad prefill dims shape_n={self.shape_n}, shape_k={self.shape_k}, tile_n={self.tile_n}",
        )
        _require(
            self.kT in VALID_PREFILL_BF16_KTS,
            f"prefill kT must be in {VALID_PREFILL_BF16_KTS}, got {self.kT}",
        )
        _require(
            self.warps_m in (1, 2, 4) and self.warps_n in (4, 8) and self.warps_m * self.warps_n <= 16,
            f"bad prefill warps ({self.warps_m}x{self.warps_n})",
        )
        _require(
            self.tile_n % (self.warps_n * 16) == 0 and (self.tile_n // self.warps_n) // 16 in (1, 2),
            f"bad prefill N-strip geometry tile_n={self.tile_n}, warps_n={self.warps_n}",
        )
        _require(
            self.kT % (self.warps_m * 8) == 0,
            f"bad prefill M-tile geometry kT={self.kT}, warps_m={self.warps_m}",
        )
        mt_warp = (self.kT // 8) // self.warps_m
        _require(
            mt_warp >= 2 and mt_warp % 2 == 0,
            f"bad prefill kMT_warp={mt_warp} (need even >= 2) for kT={self.kT}, warps_m={self.warps_m}",
        )
        eff_copies = _validate_copies(spec, self.copies)
        self.effective_copies = eff_copies
        self.dynamic_smem = table_smem_bytes(spec, eff_copies)
        self.block_threads = self.warps_m * self.warps_n * 32
        self.code = (
            f"{_csrc_include('prefill_bf16_engine.cuh')}\n"
            f"{_csrc_include(spec.trait_header)}\n"
            f"{_trait_static_asserts(spec)}"
            "using sm120_unified::p1_prefill_bf16_kernel;\n"
        )
        self.kernel_expr = (
            f"p1_prefill_bf16_kernel<sm120_unified::{spec.cpp_trait}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, "
            f"{eff_copies}u, {'true' if self.grouped_src else 'false'}, "
            f"{self.warps_m}u, {self.warps_n}u>"
        )
        self.prepare()


def prefill_kernel_spec(
    fmt_name: str,
    *,
    shape_n: int,
    shape_k: int,
    tile_n: int,
    kT: int,
    grouped_src: bool,
    copies: int | None = None,
) -> KernelSpec:
    """Grouped BF16 prefill kernel; ``copies=None`` takes the format's default LUT copies."""
    spec = get_exact_wire_spec(fmt_name)
    return ExactWirePrefillKernel, {
        "fmt_name": spec.name,
        "shape_n": shape_n,
        "shape_k": shape_k,
        "tile_n": tile_n,
        "kT": kT,
        "grouped_src": grouped_src,
        "copies": _validate_copies(spec, spec.default_p1_copies if copies is None else copies),
    }


@dataclasses.dataclass(kw_only=True)
class ExactWireSiluKernel(_ExactWireKernelBase):
    """Live-slot vectorized MoE activation (gated SiLU*mul or non-gated clamped ReLU^2) on grouped ``y13``."""

    name: ClassVar[str] = "sm120_moe_silu_mul_grouped"
    inter: int
    kT: int
    act_kind: int = 1

    def init_kernel(self) -> None:
        _require(self.inter > 0 and self.inter % 8 == 0, f"bad inter={self.inter}")
        _require(self.kT in VALID_PREFILL_BF16_KTS, f"bad kT={self.kT}")
        _require(self.act_kind in (1, 2), f"bad grouped act_kind={self.act_kind}")
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = f"{_csrc_include('common.cuh')}\nusing sm120_unified::sm120_moe_silu_mul_grouped;\n"
        if self.act_kind == 1:
            self.kernel_expr = f"sm120_moe_silu_mul_grouped<{self.inter}u, {self.kT}u>"
        else:
            self.kernel_expr = f"sm120_moe_silu_mul_grouped<{self.inter}u, {self.kT}u, {self.act_kind}u>"
        self.prepare()


def silu_kernel_spec(inter: int, kT: int, *, act_kind: int = 1) -> KernelSpec:
    """Grouped activation kernel between the two prefill GEMMs."""
    return ExactWireSiluKernel, {"inter": inter, "kT": kT, "act_kind": int(act_kind)}


@dataclasses.dataclass(kw_only=True)
class ExactWireFinalizeKernel(_ExactWireKernelBase):
    """Deterministic ascending top-k weighted reduction over ``y2`` -> ``out`` (BF16 or FP16)."""

    name: ClassVar[str] = "sm120_moe_finalize"
    hidden: int
    act_dtype: str = "bf16"
    cols_per_cta: int = 256

    def init_kernel(self) -> None:
        _require(self.hidden > 0 and self.hidden % 16 == 0, f"hidden={self.hidden} must be multiple of 16")
        _require(self.cols_per_cta in (256, 1024), f"cols_per_cta={self.cols_per_cta} must be 256 or 1024")
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        self.dynamic_smem = 0
        self.block_threads = 128
        self.code = f"{_csrc_include('common.cuh')}\nusing sm120_unified::sm120_moe_finalize;\n"
        self.kernel_expr = f"sm120_moe_finalize<{self.hidden}u, {cpp_act}, {self.cols_per_cta}u>"
        self.prepare()


def finalize_kernel_spec(hidden: int, m: int, act_dtype: torch.dtype = torch.bfloat16) -> KernelSpec:
    """Finalize kernel of a pass of ``m`` tokens (small passes split the columns over more CTAs)."""
    _, act_tag = _act_cpp_and_tag(act_dtype)
    return ExactWireFinalizeKernel, {
        "hidden": hidden,
        "act_dtype": act_tag,
        "cols_per_cta": 256 if m <= FINALIZE_SMALL_M_MAX_TOKENS else 1024,
    }
