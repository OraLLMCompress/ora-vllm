"""EXL3 native-bpw strip-major exact_wire registry, packers, checkpoint converter, and CPU reference.

``EXL3_SPECS``, the packers, and ``ora_vllm.kernels.exact_wire`` kernels support all 11 format-spec
EXL3 rates (27 specs total):
- Integer rates ``K in {1, 2, 3, 4, 5, 6, 7, 8}`` (``k2 = 2 * K``) x procedural codebooks
  ``{"3inst": 1, "mcg": 2, "mul1": 3}``.
- Fractional half-K rates ``K in {1.5, 2.5, 3.5}`` (``k2 in {3, 5, 7}``) x ``{"mul1": 3}`` only.

Checkpoint schemas accept all 11 rates (27 specs: ``K1..K8`` and ``K1.5/2.5/3.5``).

Explicitly rejects ``tlut`` (codebook 0 / ``None``), unknown codebooks, floating-point ``b_dtype``,
``qtip_output_hadamard == False``, ``qtip_hadamard_block != 128``, non-``mul1`` fractional rates,
and unsupported rates (e.g. ``4.5..7.5``) with ``ValueError`` (never ``assert``).

Wire layout (strip-major, 100% native bpw parity, unrotated MSB-first uint32 rings):
- Single expert: ``int32 (N // 128, K // 256, 512 * k2)``
- MoE stack:     ``int32 (E, N // 128, K // 256, 512 * k2)``
- Inner ``(rb, kc)`` chunk: ``uint32[strip=0..7][ks=0..15][word=0..4*k2-1]``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ora_vllm.kernels.formats._specs import (
    EXL3_CODEBOOKS,
    TRELLIS_CODEBOOK_IDS,
    trellis_codebook_lut,
    trellis_words,
    unrotate_stream,
)

ROWS = 128
CHUNK_K = 256
TILE = 16

SUPPORTED_INT_RATES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
SUPPORTED_FRAC_RATES: tuple[float, ...] = (1.5, 2.5, 3.5)
SUPPORTED_RATES: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)
SUPPORTED_K2S: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
SUPPORTED_CODEBOOKS: dict[str, int] = {cb: TRELLIS_CODEBOOK_IDS[cb] for cb in EXL3_CODEBOOKS}
_CODEBOOK_ID_TO_NAME: dict[int, str] = {v: k for k, v in SUPPORTED_CODEBOOKS.items()}


def _require(cond: bool, msg: str) -> None:
    """Unconditional runtime check (never stripped by ``python -O``)."""
    if not cond:
        raise ValueError(msg)


def _normalize_rate(rate: int | float) -> int | float:
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ValueError(f"Unsupported EXL3 rate {rate!r}; supported rates: {SUPPORTED_RATES}")
    r_f = float(rate)
    norm: int | float = int(r_f) if r_f.is_integer() else r_f
    _require(
        norm in SUPPORTED_RATES,
        f"Unsupported EXL3 rate {rate!r}; supported rates: {SUPPORTED_RATES}",
    )
    return norm


@dataclass(frozen=True)
class Exl3WireSpec:
    name: str              # e.g. "K2:mcg", "K2.5:mul1"
    rate: int | float      # 1..8 or 1.5, 2.5, 3.5
    k2: int                # 2 * rate in {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16}
    codebook: str          # "3inst" | "mcg" | "mul1"
    codebook_id: int       # 1 | 2 | 3

    @property
    def cpp_trait(self) -> str:
        return f"TraitEXL3<{self.k2}u, {self.codebook_id}u>"

    @property
    def trait_header(self) -> str:
        return "traits_exl3.cuh"

    @property
    def words(self) -> int:
        return 4 * self.k2

    @property
    def units(self) -> int:
        return self.k2

    @property
    def tail(self) -> int:
        return 0

    @property
    def bytes_per_256(self) -> int:
        return 16 * self.k2

    @property
    def bpw(self) -> float:
        return float(self.rate)

    @property
    def is_frac(self) -> bool:
        return (self.k2 & 1) == 1

    @property
    def format_label(self) -> str:
        default_cb = "mul1" if self.is_frac else "mcg"
        stem = f"K{self.rate}"
        return stem if self.codebook == default_cb else f"{stem}:{self.codebook}"


def _build_exl3_specs() -> dict[str, Exl3WireSpec]:
    specs: dict[str, Exl3WireSpec] = {}
    for r in SUPPORTED_RATES:
        k2 = int(round(2 * r))
        cbs = ("mul1",) if (k2 & 1) else EXL3_CODEBOOKS
        for cb in cbs:
            key = f"K{r}:{cb}"
            specs[key] = Exl3WireSpec(
                name=key,
                rate=r,
                k2=k2,
                codebook=cb,
                codebook_id=SUPPORTED_CODEBOOKS[cb],
            )
    return specs


EXL3_SPECS: dict[str, Exl3WireSpec] = _build_exl3_specs()


def resolve_exl3_spec(label: str) -> Exl3WireSpec:
    """Resolve an EXL3 spec label (e.g. ``'K2'``, ``'K2:mcg'``, ``'K2.5'``, ``'K2.5:mul1'``).

    Rejects non-EXL3 codebook, ``tlut``, non-``mul1`` fractional rates, and unsupported rates with ``ValueError``.
    """
    _require(isinstance(label, str) and len(label) >= 2, f"Invalid EXL3 label {label!r}")
    if label in EXL3_SPECS:
        return EXL3_SPECS[label]
    if "tlut" in label.lower():
        raise ValueError(f"QTIP tlut codebook ({label!r}) is not supported by EXL3 exact_wire")
    if not label.startswith("K"):
        raise ValueError(f"Unknown EXL3 label {label!r}; expected 'K<rate>[:<codebook>]'")
    stem, sep, cb = label[1:].partition(":")
    try:
        r_f = float(stem)
    except ValueError as exc:
        raise ValueError(f"Cannot parse EXL3 rate in {label!r}") from exc
    rate = _normalize_rate(r_f)
    k2 = int(round(2 * rate))
    if not sep:
        cb = "mul1" if (k2 & 1) else "mcg"
    _require(
        cb in SUPPORTED_CODEBOOKS,
        f"Unsupported EXL3 codebook {cb!r} in {label!r}; supported: {tuple(SUPPORTED_CODEBOOKS)}",
    )
    if (k2 & 1) and cb != "mul1":
        raise ValueError(
            f"Fractional half-K rate K{rate} requires codebook 'mul1', got {cb!r}"
        )
    return EXL3_SPECS[f"K{rate}:{cb}"]


def _resolve_codebook_name(raw: Any) -> tuple[str | None, str | None]:
    """Normalize a schema ``qtip_codebook`` value into ``(name_or_none, reject_reason_or_none)``."""
    if raw is None or (isinstance(raw, int) and not isinstance(raw, bool) and raw == 0):
        return None, "EXL3 exact_wire rejects relaxml tlut (qtip_codebook=None/0)"
    if isinstance(raw, bool):
        return None, f"Invalid EXL3 qtip_codebook {raw!r}"
    if isinstance(raw, int):
        name = _CODEBOOK_ID_TO_NAME.get(raw)
        if name is None:
            return None, (
                f"Unsupported EXL3 qtip_codebook id {raw}; supported: {tuple(SUPPORTED_CODEBOOKS.items())}"
            )
        return name, None
    if isinstance(raw, str):
        if raw.lower() == "tlut":
            return None, "EXL3 exact_wire rejects relaxml tlut (qtip_codebook='tlut')"
        if raw in SUPPORTED_CODEBOOKS:
            return raw, None
        return None, (
            f"Unsupported EXL3 qtip_codebook {raw!r}; supported: {tuple(SUPPORTED_CODEBOOKS)}"
        )
    return None, f"Unsupported EXL3 qtip_codebook {raw!r}"


def _exl3_schema_reject_reason(weight_schema: Any) -> str | None:
    """Return an explicit diagnostic reason when ``weight_schema`` cannot map to EXL3 exact_wire."""
    from humming import dtypes
    from humming.config import WeightScale2Type
    from humming.schema.humming import HummingWeightSchema

    from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec, qtip_rate

    if not isinstance(weight_schema, (HummingWeightSchema, Exl3CheckpointSpec)):
        return (
            f"EXL3 exact_wire requires Exl3CheckpointSpec or HummingWeightSchema, "
            f"got {type(weight_schema).__name__}"
        )
    if not bool(getattr(weight_schema, "use_qtip_trellis", False)):
        return "EXL3 exact_wire requires use_qtip_trellis=True"
    if not bool(getattr(weight_schema, "qtip_output_hadamard", True)):
        return "EXL3 exact_wire requires qtip_output_hadamard=True"
    if not isinstance(weight_schema.b_dtype, dtypes.IntegerType):
        return (
            f"EXL3 exact_wire requires integer b_dtype, got {weight_schema.b_dtype!r}"
        )
    if getattr(weight_schema, "weight_scale_2_type", None) not in (None, WeightScale2Type.NONE):
        return (
            f"EXL3 exact_wire does not support secondary scales "
            f"(weight_scale_2_type={weight_schema.weight_scale_2_type!r})"
        )
    if getattr(weight_schema, "hadamard_block_size", 0) not in (0, 1, None):
        return (
            f"EXL3 exact_wire does not support hadamard_block_size={weight_schema.hadamard_block_size!r}"
        )

    cb_name, cb_err = _resolve_codebook_name(getattr(weight_schema, "qtip_codebook", None))
    if cb_err is not None or cb_name is None:
        return cb_err or "Invalid EXL3 codebook"
    if int(getattr(weight_schema, "qtip_hadamard_block", 0)) != ROWS:
        return (
            f"EXL3 exact_wire requires qtip_hadamard_block=={ROWS}, "
            f"got {getattr(weight_schema, 'qtip_hadamard_block', None)!r}"
        )
    rate = _normalize_rate(qtip_rate(weight_schema))
    if f"K{rate}:{cb_name}" not in EXL3_SPECS:
        return f"Unsupported EXL3 spec K{rate}:{cb_name}"
    return None


def resolve_checkpoint_exl3_exact_wire_spec(weight_schema: Any) -> Exl3WireSpec | None:
    """Return the :class:`Exl3WireSpec` if ``weight_schema`` is a supported EXL3 checkpoint schema
    (all 11 rates / 27 specs in :data:`EXL3_SPECS`), or ``None`` for any other schema
    (including non-EXL3 codebook, tlut, floating ``b_dtype``, full-dim RHT ``qtip_hadamard_block=0``, or non-EXL3)."""
    if _exl3_schema_reject_reason(weight_schema) is not None:
        return None
    from ora_vllm.kernels.formats.schemas import qtip_rate

    cb_name, _ = _resolve_codebook_name(weight_schema.qtip_codebook)
    if cb_name is None:
        return None
    rate = _normalize_rate(qtip_rate(weight_schema))
    return EXL3_SPECS[f"K{rate}:{cb_name}"]


def is_unit_weight_scale_tensor(tensor: torch.Tensor) -> bool:
    """True when ``tensor`` is strictly all-ones floating point (NaN/Inf fail ``== 1.0``)."""
    return tensor.is_floating_point() and bool((tensor == 1.0).all().item())


def resolve_humming_fields_exl3_exact_wire_spec(meta: Any) -> Exl3WireSpec | None:
    """Resolve an :class:`Exl3WireSpec` from a ``LayerConfig`` / ``HummingLayerMeta``
    without constructing unrelated fields.

    Returns ``None`` for any non-EXL3, non-EXL3 codebook, tlut, non-128 Hadamard, non-output-Hadamard,
    secondary-scaled, or unsupported-rate layer.
    """
    from humming import dtypes
    from humming.config import WeightScale2Type

    from ora_vllm.kernels.formats.schemas import qtip_rate

    if getattr(meta, "exl3_exact", None):
        return resolve_exl3_spec(str(meta.exl3_exact))
    if not bool(getattr(meta, "use_qtip_trellis", False)):
        return None
    if not isinstance(getattr(meta, "b_dtype", None), dtypes.IntegerType):
        return None
    if bool(getattr(meta, "has_zero_point", False)):
        return None
    if not bool(getattr(meta, "qtip_output_hadamard", True)):
        return None
    if getattr(meta, "weight_scale_2_type", None) not in (None, WeightScale2Type.NONE):
        return None
    if getattr(meta, "_source_weight_scale_2_type", None) not in (None, WeightScale2Type.NONE):
        return None
    if getattr(meta, "hadamard_block_size", 0) not in (0, 1, None):
        return None
    if getattr(meta, "_source_hadamard_block_size", 0) not in (0, 1, None):
        return None
    cb_name, cb_err = _resolve_codebook_name(getattr(meta, "qtip_codebook", None))
    if cb_err is not None or cb_name is None:
        return None
    if int(getattr(meta, "qtip_hadamard_block", 0)) != ROWS:
        return None
    try:
        rate = _normalize_rate(qtip_rate(meta))
    except ValueError:
        return None
    k2 = int(round(2 * rate))
    if (k2 & 1) and cb_name != "mul1":
        return None
    return EXL3_SPECS[f"K{rate}:{cb_name}"]


def _pack_single_expert_trellis(trellis_3d: torch.Tensor, k2: int) -> torch.Tensor:
    k16, n16, _ = trellis_3d.shape
    kb = k16 // 16
    rb = n16 // 8
    words32 = trellis_3d.contiguous().view(torch.int32)  # (k16, n16, 4 * k2)
    w = words32.reshape(kb, 16, rb, 8, 4 * k2)
    # (kb, ks=16, rb, strip=8, word) -> (rb, kb, strip=8, ks=16, word)
    return w.permute(2, 0, 3, 1, 4).contiguous().reshape(rb, kb, 128 * 4 * k2)


def pack_exl3_exact_wire(trellis_int16: torch.Tensor, k2: int) -> torch.Tensor:
    """Bit-preserving repack of int16 trellis into strip-major exact_wire.

    Input:  ``int16 (K // 16, N // 16, 8 * k2)`` or ``(E, K // 16, N // 16, 8 * k2)``
    Output: ``int32 (N // 128, K // 256, 512 * k2)`` or ``(E, N // 128, K // 256, 512 * k2)``

    For 4D MoE stacks, preallocates the output once and packs expert-by-expert (1-copy peak).
    """
    _require(k2 in SUPPORTED_K2S, f"Unsupported EXL3 k2={k2}; supported: {SUPPORTED_K2S}")
    _require(
        trellis_int16.dtype == torch.int16,
        f"trellis must be int16, got {trellis_int16.dtype}",
    )
    _require(
        trellis_int16.ndim in (3, 4),
        f"trellis must be 3D or 4D, got shape {tuple(trellis_int16.shape)}",
    )
    *lead, k16, n16, w16 = trellis_int16.shape
    _require(w16 == 8 * k2, f"trellis last dim {w16} != 8 * k2 = {8 * k2}")
    _require(
        k16 > 0 and k16 % 16 == 0,
        f"K={k16 * 16} must be a positive multiple of {CHUNK_K} (k16={k16})",
    )
    _require(
        n16 > 0 and n16 % 8 == 0,
        f"N={n16 * 16} must be a positive multiple of {ROWS} (n16={n16})",
    )
    if not lead:
        return _pack_single_expert_trellis(trellis_int16, k2)

    e_local = int(lead[0])
    _require(e_local >= 1, f"num_experts must be >= 1, got {e_local}")
    rb = n16 // 8
    kb = k16 // 16
    out = torch.empty((e_local, rb, kb, 128 * 4 * k2), dtype=torch.int32, device=trellis_int16.device)
    for e in range(e_local):
        out[e].copy_(_pack_single_expert_trellis(trellis_int16[e], k2))
    return out


def unpack_exl3_exact_wire(wire: torch.Tensor, k2: int) -> torch.Tensor:
    """Inverse of :func:`pack_exl3_exact_wire` -> ``int16 (..., K // 16, N // 16, 8 * k2)``."""
    _require(k2 in SUPPORTED_K2S, f"Unsupported EXL3 k2={k2}; supported: {SUPPORTED_K2S}")
    _require(wire.dtype == torch.int32, f"wire must be int32, got {wire.dtype}")
    _require(wire.ndim in (3, 4), f"wire must be 3D or 4D, got shape {tuple(wire.shape)}")
    *lead, rb, kb, flat = wire.shape
    _require(rb > 0 and kb > 0, f"wire rb={rb}, kb={kb} must be positive")
    _require(flat == 128 * 4 * k2, f"wire flat dim {flat} != 512 * k2 = {512 * k2}")

    w = wire.contiguous().reshape(*lead, rb, kb, 8, 16, 4 * k2)
    if lead:
        w = w.permute(0, 2, 4, 1, 3, 5).contiguous()
        return w.reshape(lead[0], kb * 16, rb * 8, 4 * k2).view(torch.int16)
    w = w.permute(1, 3, 0, 2, 4).contiguous()
    return w.reshape(kb * 16, rb * 8, 4 * k2).view(torch.int16)


_PACK_ROW_CHUNK_RB = 8  # 1,024 output rows per chunk -> bounds int64 unrotate temporaries


def _canonical_humming_2d_to_exact(
    wire_2d: torch.Tensor, shape_n: int, shape_k: int, rate: int | float, k2: int
) -> torch.Tensor:
    """Unrotate one 2D canonical humming B wire ``(K // 16, (N * k2) // 4)`` -> exact_wire.

    Processes ``shape_n`` in chunks of ``1,024`` rows (``8`` 128-row blocks) into a preallocated
    output tensor so int64 ``unrotate_stream`` temporaries stay bounded even on giant vocab heads.
    """
    words_per_tile = 8 * k2
    rb_total = shape_n // ROWS
    kb = shape_k // CHUNK_K
    k16 = shape_k // TILE
    w16_all = wire_2d.contiguous().view(torch.uint16).reshape(k16, shape_n // 64, 4, words_per_tile)
    out = torch.empty((rb_total, kb, 128 * 4 * k2), dtype=torch.int32, device=wire_2d.device)
    for rb0 in range(0, rb_total, _PACK_ROW_CHUNK_RB):
        rb_c = min(_PACK_ROW_CHUNK_RB, rb_total - rb0)
        n64_0 = rb0 * 2
        n64_c = rb_c * 2
        # Slice (k16, n64_c, 4, words_per_tile) -> int64 only for this bounded N-chunk.
        w = w16_all[:, n64_0 : n64_0 + n64_c].to(torch.int64).permute(1, 2, 0, 3)
        words = w.reshape(rb_c * 8, k16, words_per_tile).permute(1, 0, 2)
        trellis = trellis_words(unrotate_stream(words, int(rate))).contiguous()
        out[rb0 : rb0 + rb_c].copy_(_pack_single_expert_trellis(trellis, k2))
    return out


def pack_exl3_from_canonical_humming(
    wire: torch.Tensor, shape_n: int, shape_k: int, rate: int | float
) -> torch.Tensor:
    """Convert canonical humming EXL3 wire (all 11 rates) -> strip-major exact_wire.

    Input:  ``int32 (K // 16, int(N * rate) // 2)`` or ``(E, K // 16, int(N * rate) // 2)``
    Output: ``int32 (N // 128, K // 256, 512 * k2)`` or ``(E, N // 128, K // 256, 512 * k2)``

    Uses ``ora_vllm.kernels.formats._specs`` trellis helpers directly so all 11 rates
    ``(1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)`` are supported. For 3D MoE stacks, preallocates
    the output once and converts expert-by-expert without stacking unpacked trellises.
    """
    norm_rate = _normalize_rate(rate)
    k2 = int(round(2 * norm_rate))
    _require(
        shape_n > 0 and shape_n % ROWS == 0 and shape_k > 0 and shape_k % CHUNK_K == 0,
        f"EXL3 exact_wire requires positive N % {ROWS} == 0 and K % {CHUNK_K} == 0, "
        f"got ({shape_n}, {shape_k})",
    )
    _require(
        wire.dtype == torch.int32 and wire.ndim in (2, 3),
        f"canonical wire must be 2D or 3D int32, got {wire.dtype} {tuple(wire.shape)}",
    )
    exp_2d = (shape_k // TILE, (shape_n * k2) // 4)
    if wire.ndim == 2:
        _require(
            tuple(wire.shape) == exp_2d,
            f"canonical wire shape {tuple(wire.shape)} != expected {exp_2d} for rate={norm_rate}",
        )
        return _canonical_humming_2d_to_exact(wire, shape_n, shape_k, norm_rate, k2)

    e_local = int(wire.shape[0])
    _require(e_local >= 1, f"num_experts must be >= 1, got {e_local}")
    _require(
        tuple(wire.shape[1:]) == exp_2d,
        f"canonical wire shape {tuple(wire.shape)} != expected {(e_local, *exp_2d)} for rate={norm_rate}",
    )
    out = torch.empty(
        (e_local, shape_n // ROWS, shape_k // CHUNK_K, 128 * 4 * k2),
        dtype=torch.int32,
        device=wire.device,
    )
    for e in range(e_local):
        out[e].copy_(_canonical_humming_2d_to_exact(wire[e], shape_n, shape_k, norm_rate, k2))
    return out


def verify_shared_su_gate_up(
    su_gate: torch.Tensor,
    su_up: torch.Tensor,
    *,
    expert_id: int | None = None,
) -> torch.Tensor:
    """Verify gate and up projections share identical float16 input sign vectors ``su``.

    Raises ``ValueError`` naming the exact mismatching expert whenever ``su_gate != su_up``.
    """
    _require(
        su_gate.dtype == torch.float16 and su_up.dtype == torch.float16,
        f"su_gate/su_up must be float16, got {su_gate.dtype}/{su_up.dtype}",
    )
    _require(
        su_gate.shape == su_up.shape and su_gate.ndim in (1, 2),
        f"su_gate {tuple(su_gate.shape)} and su_up {tuple(su_up.shape)} must have matching 1D or 2D shape",
    )
    _require(
        su_gate.shape[-1] > 0 and su_gate.shape[-1] % CHUNK_K == 0,
        f"su length {su_gate.shape[-1]} must be a positive multiple of {CHUNK_K}",
    )
    _require(
        bool(torch.isfinite(su_gate).all().item()) and bool(torch.isfinite(su_up).all().item()),
        "su_gate/su_up must be strictly finite",
    )
    if su_gate.ndim == 1:
        if not torch.equal(su_gate, su_up):
            exp_note = f" at expert {expert_id}" if expert_id is not None else ""
            raise ValueError(
                f"verify_shared_su_gate_up failed{exp_note}: su_gate != su_up "
                "(fused w13 requires identical su for gate and up)"
            )
        return su_gate.contiguous()
    for e in range(int(su_gate.shape[0])):
        if not torch.equal(su_gate[e], su_up[e]):
            raise ValueError(
                f"verify_shared_su_gate_up failed at expert {e}: su_gate[{e}] != su_up[{e}] "
                "(fused w13 requires shared su per expert)"
            )
    return su_gate.contiguous()


def _validate_exl3_checkpoint_tensors(
    spec: Exl3WireSpec,
    tensors: dict[str, torch.Tensor],
    shape_n: int,
    shape_k: int,
    *,
    e_local: int | None,
    validate_unit_scale: bool,
    storage_layout: str = "humming",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared validation of ``(weight, weight_scale, qtip_su, qtip_sv)`` for dense and MoE packing."""
    _require(
        storage_layout in ("humming", "native_trellis"),
        f"{spec.name}: unsupported storage_layout {storage_layout!r}",
    )
    _require(
        shape_n > 0 and shape_n % ROWS == 0 and shape_k > 0 and shape_k % CHUNK_K == 0,
        f"{spec.name}: need positive shape_n % {ROWS} == 0 and shape_k % {CHUNK_K} == 0, "
        f"got ({shape_n}, {shape_k})",
    )
    for req_key in ("weight", "qtip_su", "qtip_sv"):
        _require(
            req_key in tensors and tensors[req_key] is not None,
            f"{spec.name}: missing required checkpoint tensor {req_key!r}",
        )

    weight = tensors["weight"]
    su = tensors["qtip_su"]
    sv = tensors["qtip_sv"]
    dev = weight.device
    exp_trellis_tail = (shape_k // TILE, shape_n // TILE, 8 * spec.k2)
    if e_local is None:
        if storage_layout == "native_trellis":
            _require(
                weight.ndim == 3
                and weight.dtype == torch.int16
                and tuple(weight.shape) == exp_trellis_tail,
                f"{spec.name}: native EXL3 dense trellis must be int16 {exp_trellis_tail}, "
                f"got {weight.dtype} {tuple(weight.shape)}",
            )
        else:
            _require(
                weight.ndim == 2 and weight.dtype == torch.int32,
                f"{spec.name}: dense checkpoint weight must be 2D int32, "
                f"got {weight.dtype} {tuple(weight.shape)}",
            )
        ws_shapes = ((shape_n, 1), (shape_n,))
        su_shapes = ((shape_k,),)
        sv_shape = (shape_n,)
    else:
        if storage_layout == "native_trellis":
            _require(
                weight.ndim == 4
                and weight.dtype == torch.int16
                and int(weight.shape[0]) == e_local
                and e_local >= 1
                and tuple(weight.shape[1:]) == exp_trellis_tail,
                f"{spec.name}: native EXL3 MoE trellis must be int16 {(e_local, *exp_trellis_tail)}, "
                f"got {weight.dtype} {tuple(weight.shape)}",
            )
        else:
            _require(
                weight.ndim == 3
                and weight.dtype == torch.int32
                and int(weight.shape[0]) == e_local
                and e_local >= 1,
                f"{spec.name}: MoE checkpoint weight must be 3D int32 with E >= 1, "
                f"got {weight.dtype} {tuple(weight.shape)}",
            )
        ws_shapes = ((e_local, shape_n, 1), (e_local, shape_n))
        su_shapes = ((e_local, shape_k), (shape_k,))
        sv_shape = (e_local, shape_n)

    ws = tensors.get("weight_scale")
    if ws is not None:
        _require(
            ws.device == dev,
            f"{spec.name}: weight_scale device {ws.device} != weight device {dev}",
        )
        _require(
            ws.is_floating_point(),
            f"{spec.name}: weight_scale must be floating-point, got {ws.dtype}",
        )
        _require(
            tuple(ws.shape) in ws_shapes,
            f"{spec.name}: weight_scale shape {tuple(ws.shape)} not in {ws_shapes}",
        )
        if validate_unit_scale:
            _require(
                is_unit_weight_scale_tensor(ws),
                f"{spec.name}: EXL3 exact_wire requires strictly unit (all-ones) weight_scale; "
                "refusing to silently drop non-unit row scales",
            )

    _require(
        su.device == dev and su.dtype == torch.float16,
        f"{spec.name}: qtip_su must be float16 on {dev}, got {su.dtype} on {su.device}",
    )
    _require(
        tuple(su.shape) in su_shapes,
        f"{spec.name}: qtip_su shape {tuple(su.shape)} not in {su_shapes}",
    )
    _require(
        bool(torch.isfinite(su).all().item()),
        f"{spec.name}: qtip_su contains non-finite values (NaN/Inf)",
    )

    _require(
        sv.device == dev and sv.dtype == torch.float16,
        f"{spec.name}: qtip_sv must be float16 on {dev}, got {sv.dtype} on {sv.device}",
    )
    _require(
        tuple(sv.shape) == sv_shape,
        f"{spec.name}: qtip_sv shape {tuple(sv.shape)} != {sv_shape}",
    )
    _require(
        bool(torch.isfinite(sv).all().item()),
        f"{spec.name}: qtip_sv contains non-finite values (NaN/Inf)",
    )
    return weight, su, sv


def pack_dense_exl3_exact_wire_from_checkpoint(
    weight_schema: Any,
    tensors: dict[str, torch.Tensor],
    shape_n: int,
    shape_k: int,
    *,
    validate_unit_scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert dense EXL3 checkpoint tensors into a 1-copy ``(wire_3d, su_1d, sv_1d)`` tuple.

    Enforces:
    - Supported EXL3 schema (rejects unsupported codebooks, tlut, non-128 Hadamard, no output
      Hadamard, non-mul1 fractional, unsupported rates).
    - Exact unpadded ``shape_n > 0, shape_n % 128 == 0, shape_k > 0, shape_k % 256 == 0``
      (never pads ``N`` after encoding due to 128-wide output Hadamard).
    - Strictly 2D canonical ``int32`` ``weight``, strictly unit ``weight_scale`` if present (when
      ``validate_unit_scale=True``), and finite 1D float16 ``qtip_su (K,)`` / ``qtip_sv (N,)``.
    """
    reject = _exl3_schema_reject_reason(weight_schema)
    if reject is not None:
        raise ValueError(reject)
    spec = resolve_checkpoint_exl3_exact_wire_spec(weight_schema)
    if spec is None:
        raise ValueError(f"Unsupported EXL3 schema {type(weight_schema).__name__}")

    storage_layout = str(getattr(weight_schema, "storage_layout", "humming"))
    weight, su, sv = _validate_exl3_checkpoint_tensors(
        spec,
        tensors,
        shape_n,
        shape_k,
        e_local=None,
        validate_unit_scale=validate_unit_scale,
        storage_layout=storage_layout,
    )
    if storage_layout == "native_trellis":
        wire = pack_exl3_exact_wire(weight, spec.k2)
    else:
        wire = pack_exl3_from_canonical_humming(weight, shape_n, shape_k, spec.rate)
    return wire, su.detach().contiguous(), sv.detach().contiguous()


def pack_moe_exl3_exact_wire_from_checkpoint(
    weight_schema: Any,
    tensors: dict[str, torch.Tensor],
    shape_n: int,
    shape_k: int,
    *,
    validate_unit_scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert EXL3 MoE checkpoint tensors into a 1-copy preallocated ``(wire, su, sv)`` tuple.

    Enforces:
    - Supported EXL3 schema (rejects unsupported codebooks, tlut, non-128 Hadamard, no output
      Hadamard, non-mul1 fractional, unsupported rates).
    - ``shape_n > 0``, ``shape_n % 128 == 0``, ``shape_k > 0``, ``shape_k % 256 == 0``.
    - Strictly all-ones ``weight_scale`` if present (refuses to silently drop real row scales).
    - Finite float16 ``qtip_su`` ``(E, K)`` (or shared ``(K,)``) and ``qtip_sv`` ``(E, N)`` on
      the same device as ``weight``.
    - Preallocated expert-by-expert packing (never ``torch.stack`` of unpacked experts).
    """
    reject = _exl3_schema_reject_reason(weight_schema)
    if reject is not None:
        raise ValueError(reject)
    spec = resolve_checkpoint_exl3_exact_wire_spec(weight_schema)
    if spec is None:
        raise ValueError(f"Unsupported EXL3 schema {type(weight_schema).__name__}")

    storage_layout = str(getattr(weight_schema, "storage_layout", "humming"))
    _require(
        "weight" in tensors and tensors["weight"] is not None,
        f"{spec.name}: missing required checkpoint tensor 'weight'",
    )
    raw_w = tensors["weight"]
    if storage_layout == "native_trellis":
        _require(
            raw_w.ndim == 4 and raw_w.dtype == torch.int16 and int(raw_w.shape[0]) >= 1,
            f"{spec.name}: native EXL3 MoE trellis must be 4D int16 with E >= 1, "
            f"got {raw_w.dtype} {tuple(raw_w.shape)}",
        )
    else:
        _require(
            raw_w.ndim == 3 and raw_w.dtype == torch.int32 and int(raw_w.shape[0]) >= 1,
            f"{spec.name}: checkpoint weight must be 3D int32 with E >= 1, "
            f"got {raw_w.dtype} {tuple(raw_w.shape)}",
        )
    weight, su, sv = _validate_exl3_checkpoint_tensors(
        spec,
        tensors,
        shape_n,
        shape_k,
        e_local=int(raw_w.shape[0]),
        validate_unit_scale=validate_unit_scale,
        storage_layout=storage_layout,
    )
    if storage_layout == "native_trellis":
        wire = pack_exl3_exact_wire(weight, spec.k2)
    else:
        wire = pack_exl3_from_canonical_humming(weight, shape_n, shape_k, spec.rate)
    return (
        wire,
        su.detach().clone(memory_format=torch.contiguous_format),
        sv.detach().clone(memory_format=torch.contiguous_format),
    )


def decode_exl3_exact_wire_cpu(wire: torch.Tensor, k2: int, codebook: str) -> torch.Tensor:
    """Bit-exact CPU mirror of ``TraitEXL3::decode_k16_f16`` -> ``hatW (..., N, K)`` float16."""
    _require(k2 in SUPPORTED_K2S, f"Unsupported EXL3 k2={k2}; supported: {SUPPORTED_K2S}")
    _require(
        codebook in SUPPORTED_CODEBOOKS,
        f"Unsupported EXL3 codebook {codebook!r}; supported: {tuple(SUPPORTED_CODEBOOKS)}",
    )
    if (k2 & 1) and codebook != "mul1":
        raise ValueError(f"Fractional k2={k2} requires codebook 'mul1', got {codebook!r}")
    _require(
        wire.dtype == torch.int32 and wire.ndim in (3, 4),
        f"wire must be 3D or 4D int32, got {wire.dtype} {tuple(wire.shape)}",
    )

    has_e = wire.ndim == 4
    w_in = wire.detach().cpu() if has_e else wire.detach().cpu().unsqueeze(0)
    e_cnt, rb, kb, flat = w_in.shape
    tile_words = 4 * k2
    _require(flat == 128 * tile_words, f"wire flat dim {flat} != {128 * tile_words}")

    ring_bits = 128 * k2
    a_off = k2 >> 1
    span = 4 * k2 - a_off + 16
    step = (k2 + 1) >> 1

    u32 = w_in.reshape(e_cnt, rb, kb, 8, 16, tile_words).to(torch.int64) & 0xFFFFFFFF

    lanes = torch.arange(32, dtype=torch.int64)
    raw_first = 4 * lanes * k2 + a_off + ring_bits - 16
    first = torch.where(raw_first >= ring_bits, raw_first - ring_bits, raw_first)
    word0 = first >> 5
    off0 = first & 31
    lw = int(((off0 + span).max().item() + 31) // 32)
    _require(lw in (2, 3), f"unexpected lw={lw} for k2={k2}")

    wi0 = word0
    wi1 = (word0 + 1) % tile_words
    w0 = u32[..., wi0]
    w1 = u32[..., wi1]
    w2 = u32[..., (word0 + 2) % tile_words] if lw == 3 else torch.zeros_like(w0)

    lut = trellis_codebook_lut(codebook, device=torch.device("cpu"))
    hatw = torch.empty((e_cnt, rb, 8, TILE, kb, 16, TILE), dtype=torch.float16)

    g = lanes // 4
    q = lanes % 4

    for t in range(4):
        bit0 = off0 + t * k2
        wi = bit0 >> 5
        sh = bit0 & 31
        if lw == 2:
            hi = torch.where(wi == 0, w0, w1)
            lo = torch.where(wi == 0, w1, torch.zeros_like(w1))
        else:
            hi = torch.where(wi == 0, w0, torch.where(wi == 1, w1, w2))
            lo = torch.where(wi == 0, w1, torch.where(wi == 1, w2, torch.zeros_like(w2)))
        pair64 = ((hi << 32) | lo) << sh
        pair32 = (pair64 >> 32) & 0xFFFFFFFF
        s0 = (pair32 >> 16) & 0xFFFF
        s1 = (pair32 >> (16 - step)) & 0xFFFF
        v0 = lut[s0]
        v1 = lut[s1]
        dr = 8 * (t // 2)
        dc = 8 * (t % 2)
        hatw[:, :, :, g + dr, :, :, 2 * q + dc] = v0.permute(5, 0, 1, 3, 2, 4)
        hatw[:, :, :, g + dr, :, :, 2 * q + dc + 1] = v1.permute(5, 0, 1, 3, 2, 4)

    out = hatw.reshape(e_cnt, rb * ROWS, kb * CHUNK_K).contiguous()
    return out if has_e else out.squeeze(0)


__all__ = [
    "CHUNK_K",
    "EXL3_SPECS",
    "Exl3WireSpec",
    "ROWS",
    "SUPPORTED_CODEBOOKS",
    "SUPPORTED_FRAC_RATES",
    "SUPPORTED_INT_RATES",
    "SUPPORTED_K2S",
    "SUPPORTED_RATES",
    "TILE",
    "decode_exl3_exact_wire_cpu",
    "is_unit_weight_scale_tensor",
    "pack_dense_exl3_exact_wire_from_checkpoint",
    "pack_exl3_exact_wire",
    "pack_exl3_from_canonical_humming",
    "pack_moe_exl3_exact_wire_from_checkpoint",
    "resolve_checkpoint_exl3_exact_wire_spec",
    "resolve_exl3_spec",
    "resolve_humming_fields_exl3_exact_wire_spec",
    "unpack_exl3_exact_wire",
    "verify_shared_su_gate_up",
]
