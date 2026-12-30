"""The exact wires of the exact-GGUF routes (``ora_vllm.kernels.ops.gguf_exact``): a GGUF weight's block fields,
repacked at load into the one layout that both the decode GEMV (small M) and the prefill GEMM (large M) read. Each
wire holds the GGUF blocks' bytes and nothing else.

IQ3_S, per (128-row block, 256-k chunk), 27 int32 words per row:

* words 0-17: the chunk's 64 9-bit grid indices (``qs | qh << 8``) as an LSB-first bit stream;
* words 18-25: the 256 signs, one word per 32-weight group G: bit i is the sign of weight 32 G + 2 i, bit 16 +
i the sign of weight 32 G + 2 i + 1 (so a kernel masks the FP16 pair (2 i, 2 i + 1) with one shift);
* word 26: the 8 scale nibbles (nibble g: weights 32 g .. 32 g + 31), GGUF's 4 scale bytes.

Stored as ``wire`` (N / 128, K / 256, 27 * 128) int32: words 0-23 as 6 units of (128 rows x 4 words), then
words 24-26 as 3 x 128 rows. The per-256 scale ``d`` is ``dscale`` (N / 128, K / 256, 128) FP16. Wire and d
hold the GGUF block's 110 bytes per 256 weights (3.4375 bpw).

Q4_K, per (128-row block, 256-k chunk), the GGUF block's 144 bytes per row unchanged, as 36 words: word 0 ``d |
dmin << 16`` (FP16 bits), words 1-3 the 12 packed 6-bit scale and min bytes, words 4-35 the 128 code bytes
(byte 32 j + l: low nibble weight 64 j + l, high nibble weight 64 j + 32 + l). Stored as ``wire`` (N / 128, K /
256, 36 * 128) int32: 9 units of (128 rows x 4 words), unit u of row r at words 4 (128 u + r) .. + 3 (so one
16-byte load per row and unit, conflict-free and coalesced, and the chunk is one contiguous copy). 4.5 bpw; no
separate scale tensor. """

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

ROWS = 128
CHUNK_K = 256
WORDS = 27
Q4K_WORDS = 36  # 9 units of 4 words: the 144-byte GGUF Q4_K block per row and chunk
Q4K_BLOCK_BYTES = 144
UNIT_WORDS = 24  # words in the 16-byte units; the rest are the tail
ROW_CHUNK = 2048  # rows packed per step at load (bounds the int64 intermediates)


def _to_int32(words: torch.Tensor) -> torch.Tensor:
    """int64 values in [0, 2^32) as int32 bit patterns."""
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def _index_words(gi: torch.Tensor) -> torch.Tensor:
    """(nb, 64) 9-bit indices -> (nb, 18) int64 words of their LSB-first stream."""
    nb, device = gi.shape[0], gi.device
    pos = 9 * torch.arange(64, device=device)
    shifted = gi << (pos % 32)  # < 2^40: the low word and the bits that cross into the next
    words = torch.zeros(nb, 19, dtype=torch.int64, device=device)
    words.scatter_add_(1, (pos // 32).expand(nb, 64), shifted & 0xFFFFFFFF)
    words.scatter_add_(1, (pos // 32 + 1).expand(nb, 64), shifted >> 32)
    return words[:, :18]  # the last index ends at bit 576: column 18 only receives zeros


def _sign_words(sign: torch.Tensor) -> torch.Tensor:
    """(nb, 32) sign bytes (bit j of byte b: weight 8 b + j negative) -> (nb, 8) int64 repacked sign words."""
    nb, device = sign.shape[0], sign.device
    bits = ((sign.unsqueeze(-1) >> torch.arange(8, device=device)) & 1).reshape(nb, 8, 16, 2)
    shifts = torch.arange(16, device=device)
    return (bits[..., 0] << shifts).sum(-1) | (bits[..., 1] << (shifts + 16)).sum(-1)


def _pack(n: int, k: int, d: torch.Tensor, fields_of) -> tuple[torch.Tensor, torch.Tensor]:
    """The wire of an (N, K) weight whose rows [r0, r1) have the GGUF fields ``fields_of(r0, r1)`` =
    (grid_idx, sign, group_scale), packed ROW_CHUNK rows at a time into the preallocated wire; and dscale from
    d (N, K / 256)."""
    if n % ROWS or k % CHUNK_K:
        raise ValueError(f"exact IQ3_S wire needs N % {ROWS} == 0 and K % {CHUNK_K} == 0, got ({n}, {k})")
    kb = k // CHUNK_K
    device = d.device
    wire = torch.empty(n // ROWS, kb, WORDS * ROWS, dtype=torch.int32, device=device)
    for r0 in range(0, n, ROW_CHUNK):
        r1 = min(n, r0 + ROW_CHUNK)
        nb = (r1 - r0) * kb
        grid_idx, sign, group_scale = fields_of(r0, r1)
        gi = grid_idx.to(torch.int64).reshape(nb, 64)
        sg = sign.to(torch.int64).reshape(nb, 32)
        gs = group_scale.to(torch.int64).reshape(nb, 8)
        scale_word = (gs << (4 * torch.arange(8, device=device))).sum(-1, keepdim=True)
        words = _to_int32(torch.cat([_index_words(gi), _sign_words(sg), scale_word], dim=1))
        w = words.reshape((r1 - r0) // ROWS, ROWS, kb, WORDS).permute(0, 2, 3, 1)  # (rb, kb, word, row)
        units = w[:, :, :UNIT_WORDS].reshape(-1, kb, 6, 4, ROWS).transpose(3, 4)
        tail = w[:, :, UNIT_WORDS:]
        wire[r0 // ROWS : r1 // ROWS] = torch.cat(
            [units.reshape(-1, kb, UNIT_WORDS * ROWS), tail.reshape(-1, kb, 3 * ROWS)], dim=2)
    dscale = d.to(torch.float16).reshape(n // ROWS, ROWS, kb).transpose(1, 2).contiguous()
    return wire, dscale


def iq3s_exact_wire(
    grid_idx: torch.Tensor, sign: torch.Tensor, group_scale: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact wire and dscale of an (N, K) IQ3_S weight from its GGUF fields, row-major: ``grid_idx`` (N, K
    / 4) 9-bit indices, ``sign`` (N, K / 8) sign bytes, ``group_scale`` (N, K / 32) 4-bit codes, ``d`` (N, K /
    256) FP16. Runs on the fields' device."""
    return _pack(grid_idx.shape[0], grid_idx.shape[1] * 4, d,
                 lambda r0, r1: (grid_idx[r0:r1], sign[r0:r1], group_scale[r0:r1]))


def iq3s_exact_fields(wire: torch.Tensor, dscale: torch.Tensor) -> dict[str, torch.Tensor]:
    """The inverse of :func:`iq3s_exact_wire`: ``{grid_idx, sign, group_scale, d}`` (int64, d FP16),
    row-major."""
    rb, kb = wire.shape[:2]
    units = wire[:, :, : UNIT_WORDS * ROWS].reshape(rb, kb, 6, ROWS, 4).transpose(3, 4)
    units = units.reshape(rb, kb, UNIT_WORDS, ROWS)
    w = torch.cat([units, wire[:, :, UNIT_WORDS * ROWS :].reshape(rb, kb, 3, ROWS)], dim=2)
    words = w.permute(0, 3, 1, 2).reshape(rb * ROWS * kb, WORDS).to(torch.int64) & 0xFFFFFFFF
    device = wire.device
    pos = 9 * torch.arange(64, device=device)
    stream = words[:, :18]
    nxt = torch.cat([stream[:, 1:], torch.zeros_like(stream[:, :1])], dim=1)
    both = stream[:, pos // 32] | (nxt[:, pos // 32] << 32)
    gi = (both >> (pos % 32)) & 0x1FF
    sw = words[:, 18:26]
    shifts = torch.arange(16, device=device)
    even, odd = (sw.unsqueeze(-1) >> shifts) & 1, (sw.unsqueeze(-1) >> (shifts + 16)) & 1
    bits = torch.stack([even, odd], dim=-1).reshape(-1, 32, 8)
    sign = (bits << torch.arange(8, device=device)).sum(-1)
    gs = (words[:, 26:27] >> (4 * torch.arange(8, device=device))) & 0xF
    n = rb * ROWS
    return {
        "grid_idx": gi.reshape(n, -1),
        "sign": sign.reshape(n, -1),
        "group_scale": gs.reshape(n, -1),
        "d": dscale.transpose(1, 2).reshape(n, kb),
    }


def iq3s_exact_from_tight(
    weight: torch.Tensor, weight_scale: torch.Tensor, zero_point: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    raise ValueError("tight IQ3_S legacy layout is unsupported; pack directly from GGUF superblocks")


def _q4k_units(blocks: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Row-major GGUF Q4_K block bytes (n, k / 256 * 144) uint8 -> the wire's (n / 128, k / 256, 36 * 128) int32
    (a permutation of whole 16-byte units)."""
    kb = k // CHUNK_K
    words = blocks.contiguous().view(torch.int32).reshape(n // ROWS, ROWS, kb, 9, 4)
    return words.permute(0, 2, 3, 1, 4).reshape(n // ROWS, kb, Q4K_WORDS * ROWS).contiguous()


def _check_q4k_shape(n: int, k: int) -> None:
    if n % ROWS or k % CHUNK_K:
        raise ValueError(f"exact Q4_K wire needs N % {ROWS} == 0 and K % {CHUNK_K} == 0, got ({n}, {k})")


def q4k_exact_from_blocks(blocks: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """The exact Q4_K wire of an (N, K) weight from its GGUF block bytes, row-major ``(N, K / 256 * 144)`` uint8
    (a .gguf file's tensor data). Runs on the blocks' device."""
    _check_q4k_shape(n, k)
    if blocks.dtype != torch.uint8 or blocks.numel() != n * k // CHUNK_K * Q4K_BLOCK_BYTES:
        raise ValueError(f"expected {n * k // CHUNK_K} Q4_K blocks of {Q4K_BLOCK_BYTES} B as uint8")
    return _q4k_units(blocks.reshape(n, -1), n, k)


def q4k_exact_blocks(wire: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`q4k_exact_from_blocks`: row-major GGUF block bytes ``(N, K / 256 * 144)`` uint8."""
    rb, kb = wire.shape[:2]
    rows = wire.reshape(rb, kb, 9, ROWS, 4).permute(0, 3, 1, 2, 4).contiguous()
    return rows.view(torch.uint8).reshape(rb * ROWS, kb * Q4K_BLOCK_BYTES)


def q4k_exact_wire(sidecar: dict[str, torch.Tensor]) -> torch.Tensor:
    """The exact Q4_K wire from a k-quant sidecar (``qweight``, ``super_group_scale``,
    ``group_scale_quant``, ``super_group_zero``, ``group_zero_quant``), packed ROW_CHUNK rows at a time."""
    from ora_vllm.kernels.formats.schemas import pack_kquant_sidecar_to_blocks

    n, k = sidecar["qweight"].shape
    _check_q4k_shape(n, k)
    wire = torch.empty(n // ROWS, k // CHUNK_K, Q4K_WORDS * ROWS, dtype=torch.int32,
                       device=sidecar["qweight"].device)
    for r0 in range(0, n, ROW_CHUNK):
        r1 = min(n, r0 + ROW_CHUNK)
        part = {name: t[r0:r1] for name, t in sidecar.items()}
        blocks = pack_kquant_sidecar_to_blocks("Q4_K", part)
        wire[r0 // ROWS : r1 // ROWS] = _q4k_units(blocks.reshape(r1 - r0, -1), r1 - r0, k)
    return wire


def q4k_exact_from_compressed(
    weight: torch.Tensor, weight_scale: torch.Tensor, zero_point: torch.Tensor
) -> torch.Tensor:
    """The exact Q4_K wire from humming's compressed-scale k-quant tensors as the schema converts them
    (``KQuantWeightSchema(compress_scales=True)``, before the layer's repack): ``weight`` (N, K / 8) int32, code
    k at bits 4 (k % 8) of word k / 8; ``weight_scale`` (N, K / 32) int16 ``sc | m << 8``; ``zero_point`` (N, K /
    256) int32 ``d | dmin << 16`` (FP16 bits). ROW_CHUNK rows at a time."""
    n, k = weight.shape[0], weight.shape[1] * 8
    _check_q4k_shape(n, k)
    shifts = 4 * torch.arange(8, device=weight.device, dtype=torch.int32)
    wire = torch.empty(n // ROWS, k // CHUNK_K, Q4K_WORDS * ROWS, dtype=torch.int32, device=weight.device)
    for r0 in range(0, n, ROW_CHUNK):
        r1 = min(n, r0 + ROW_CHUNK)
        codes = (weight[r0:r1].unsqueeze(-1) >> shifts) & 15
        entries = weight_scale[r0:r1].to(torch.int32)
        zp = zero_point[r0:r1]
        sidecar = {
            "qweight": codes.reshape(r1 - r0, k).to(torch.uint8),
            "super_group_scale": (zp & 0xFFFF).to(torch.int16).view(torch.float16),
            "group_scale_quant": (entries & 0xFF).to(torch.uint8),
            "super_group_zero": ((zp >> 16) & 0xFFFF).to(torch.int16).view(torch.float16),
            "group_zero_quant": ((entries >> 8) & 0xFF).to(torch.uint8),
        }
        wire[r0 // ROWS : r1 // ROWS] = q4k_exact_wire(sidecar)
    return wire


# =============================================================================
# Unified GGUF exact_wire registry, MoE packers, LUT cache & loaders
# =============================================================================


def _require(cond: bool, msg: str) -> None:
    """Unconditional runtime check (never stripped by ``python -O``)."""
    if not cond:
        raise ValueError(msg)


@dataclass(frozen=True)
class FormatWireSpec:
    """Wire specification for one GGUF format in the exact_wire MoE engine."""

    name: str
    cpp_trait: str        # C++ struct name in namespace sm120_unified
    trait_header: str     # header filename inside ora_vllm/kernels/csrc/exact_wire/
    family: str           # "kquant" | "lattice" | "iq1" | "iq4" | "mxfp4"
    block_size: int       # 256 (or 32 for IQ4_NL / MXFP4, grouped 8 per 256-K chunk)
    block_bytes: int      # native GGML bytes per block_size weights
    words: int            # int32 words per row per 256-K superblock chunk in `wire`
    units: int            # 16B (4-word) units per row
    tail: int             # 4B tail words per row (words == 4 * units + tail)
    dscale_pos: str       # "none" | "head" | "tail" | "iq3s_exact"
    act_k_order: str = "natural"  # "natural" | "quad0213"
    min_groups: int = 0           # 0 | 8 | 16
    needs_table: bool = False
    table_entries: int = 0
    table_entry_bytes: int = 4
    default_p1_copies: int = 0
    i8_group32: bool = True

    @property
    def bytes_per_256(self) -> int:
        return self.block_bytes * (CHUNK_K // self.block_size)

    @property
    def bpw(self) -> float:
        return (self.bytes_per_256 * 8.0) / float(CHUNK_K)

    @property
    def has_dscale(self) -> bool:
        return self.dscale_pos != "none"

    @property
    def table_bytes_per_copy(self) -> int:
        return (self.table_entries * self.table_entry_bytes) if self.needs_table else 0


EXACT_WIRE_SPECS: dict[str, FormatWireSpec] = {
    # --- K-Quants (5 formats) ---
    "Q2_K": FormatWireSpec(
        "Q2_K", "TraitQ2K", "traits_kquant.cuh", "kquant", 256, 84, 21, 5, 1, "none", "quad0213", 16
    ),
    "Q3_K": FormatWireSpec(
        "Q3_K", "TraitQ3K", "traits_kquant.cuh", "kquant", 256, 110, 27, 6, 3, "tail", "quad0213", 0
    ),
    "Q4_K": FormatWireSpec(
        "Q4_K", "TraitQ4K", "traits_kquant.cuh", "kquant", 256, 144, 36, 9, 0, "none", "quad0213", 8
    ),
    "Q5_K": FormatWireSpec(
        "Q5_K", "TraitQ5K", "traits_kquant.cuh", "kquant", 256, 176, 44, 11, 0, "none", "quad0213", 8
    ),
    "Q6_K": FormatWireSpec(
        "Q6_K", "TraitQ6K", "traits_kquant.cuh", "kquant", 256, 210, 52, 13, 0, "tail", "quad0213", 0,
        i8_group32=False,
    ),
    # --- Magnitude Lattice (5 formats, native bpw parity) ---
    "IQ2_XXS": FormatWireSpec(
        "IQ2_XXS", "TraitIQ2XXS", "traits_lattice.cuh", "lattice", 256, 66, 16, 4, 0,
        "head", needs_table=True, table_entries=256, table_entry_bytes=8, default_p1_copies=1,
    ),
    "IQ2_XS": FormatWireSpec(
        "IQ2_XS", "TraitIQ2XS", "traits_lattice.cuh", "lattice", 256, 74, 18, 4, 2,
        "head", needs_table=True, table_entries=512, table_entry_bytes=8, default_p1_copies=1,
        i8_group32=False,
    ),
    "IQ2_S": FormatWireSpec(
        "IQ2_S", "TraitIQ2S", "traits_lattice.cuh", "lattice", 256, 82, 20, 5, 0,
        "head", needs_table=True, table_entries=1024, table_entry_bytes=8, default_p1_copies=1,
        i8_group32=False,
    ),
    "IQ3_XXS": FormatWireSpec(
        "IQ3_XXS", "TraitIQ3XXS", "traits_lattice.cuh", "lattice", 256, 98, 24, 6, 0,
        "head", needs_table=True, table_entries=256, table_entry_bytes=4, default_p1_copies=1,
    ),
    "IQ3_S": FormatWireSpec(
        "IQ3_S", "TraitIQ3S", "traits_lattice.cuh", "lattice", 256, 110, 27, 6, 3,
        "iq3s_exact", needs_table=True, table_entries=512, table_entry_bytes=4, default_p1_copies=1,
    ),
    # --- 1-Bit Ternary Lattice (2 formats, native bpw parity; 4 KiB uint16 LUT) ---
    "IQ1_S": FormatWireSpec(
        "IQ1_S", "TraitIQ1S", "traits_iq1.cuh", "iq1", 256, 50, 12, 3, 0,
        "head", needs_table=True, table_entries=2048, table_entry_bytes=2, default_p1_copies=1,
    ),
    "IQ1_M": FormatWireSpec(
        "IQ1_M", "TraitIQ1M", "traits_iq1.cuh", "iq1", 256, 56, 14, 3, 2,
        "none", needs_table=True, table_entries=2048, table_entry_bytes=2, default_p1_copies=1,
        i8_group32=False,
    ),
    # --- 4-Bit Codebook & MXFP4 (3 formats, 0 LUT tables, native bpw parity) ---
    "IQ4_NL": FormatWireSpec(
        "IQ4_NL", "TraitIQ4NL", "traits_iq4_mxfp4.cuh", "iq4", 32, 18, 36, 9, 0, "none"
    ),
    "IQ4_XS": FormatWireSpec(
        "IQ4_XS", "TraitIQ4XS", "traits_iq4_mxfp4.cuh", "iq4", 256, 136, 34, 8, 2, "none"
    ),
    "MXFP4": FormatWireSpec(
        "MXFP4", "TraitMXFP4", "traits_iq4_mxfp4.cuh", "mxfp4", 32, 17, 34, 8, 2, "none"
    ),
    # --- 1-Bit Binary (1 format, 0 LUT tables, 2x 18B blocks per 256w = 1.125 bpw) ---
    "Q1_0": FormatWireSpec(
        "Q1_0", "TraitQ1_0", "traits_iq1.cuh", "iq1", 128, 18, 9, 2, 1, "none"
    ),
}

EXACT_WIRE_FORMATS: tuple[str, ...] = tuple(EXACT_WIRE_SPECS)


def get_exact_wire_spec(fmt_name: str) -> FormatWireSpec:
    """Resolve a case-insensitive exact_wire format label to its :class:`FormatWireSpec`."""
    key = fmt_name.strip().upper()
    spec = EXACT_WIRE_SPECS.get(key)
    if spec is None:
        raise ValueError(
            f"Unsupported exact_wire format {fmt_name!r}; supported: {list(EXACT_WIRE_FORMATS)}"
        )
    return spec


def _pack_units_and_tail(words_4d: torch.Tensor, spec: FormatWireSpec) -> torch.Tensor:
    """(N/128, 128, K/256, words) int32 -> (N/128, K/256, words*128) int32."""
    rb, rows, kb, w = words_4d.shape
    _require(rows == ROWS and w == spec.words, f"bad words_4d shape {tuple(words_4d.shape)} for {spec.name}")
    parts = []
    if spec.units > 0:
        u = words_4d[:, :, :, : 4 * spec.units].reshape(rb, ROWS, kb, spec.units, 4)
        u = u.permute(0, 2, 3, 1, 4).reshape(rb, kb, 4 * spec.units * ROWS)
        parts.append(u)
    if spec.tail > 0:
        t = words_4d[:, :, :, 4 * spec.units :].permute(0, 2, 3, 1).reshape(rb, kb, spec.tail * ROWS)
        parts.append(t)
    return torch.cat(parts, dim=2).contiguous() if len(parts) > 1 else parts[0].contiguous()


def _unpack_units_and_tail(wire: torch.Tensor, spec: FormatWireSpec) -> torch.Tensor:
    """(N/128, K/256, words*128) int32 -> (N/128, 128, K/256, words) int32."""
    rb, kb, flat = wire.shape
    _require(flat == spec.words * ROWS, f"bad wire flat dim {flat} != {spec.words * ROWS}")
    parts = []
    if spec.units > 0:
        u = wire[:, :, : 4 * spec.units * ROWS].reshape(rb, kb, spec.units, ROWS, 4)
        u = u.permute(0, 3, 1, 2, 4).reshape(rb, ROWS, kb, 4 * spec.units)
        parts.append(u)
    if spec.tail > 0:
        t = wire[:, :, 4 * spec.units * ROWS :].reshape(rb, kb, spec.tail, ROWS)
        t = t.permute(0, 3, 1, 2)
        parts.append(t)
    return torch.cat(parts, dim=3).contiguous() if len(parts) > 1 else parts[0].contiguous()


def pack_exact_from_blocks(
    blocks: torch.Tensor,
    fmt_name: str,
    n: int,
    k: int,
    *,
    allow_mxfp4_e255: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack row-major GGML block bytes ``(N, (K // block_size) * block_bytes)`` uint8
    into ``(wire, dscale_or_None)`` for any of the 15 supported exact_wire formats."""
    spec = get_exact_wire_spec(fmt_name)
    key = spec.name
    _require(
        n > 0 and n % ROWS == 0 and k > 0 and k % CHUNK_K == 0,
        f"{key}: need positive N % {ROWS} == 0 and K % {CHUNK_K} == 0, got ({n}, {k})",
    )
    kb = k // CHUNK_K
    _require(blocks.dtype == torch.uint8, f"{key}: blocks must be uint8, got {blocks.dtype}")
    expected_bytes = n * kb * spec.bytes_per_256
    _require(
        blocks.numel() == expected_bytes,
        f"{key}: expected {expected_bytes} uint8 bytes for ({n}, {k}), got {blocks.numel()}",
    )
    b = blocks.contiguous().reshape(n, kb, spec.bytes_per_256)

    if key == "Q4_K":
        return q4k_exact_from_blocks(b.reshape(n, -1), n, k), None

    if key == "IQ3_S":
        from ora_vllm.kernels.formats._specs import LATTICES

        fmt = LATTICES["IQ3_S"]
        st = fmt.unpack({"blocks": b.reshape(n, -1)}, shape=(n, k))
        return iq3s_exact_wire(
            st.codes.reshape(n, k // 4),
            st.sign.reshape(n, k // 8),
            st.group_scale.round().clamp(0, 15).to(torch.int64).reshape(n, k // 32),
            st.scale.reshape(n, kb),
        )

    if key == "IQ4_NL":
        # 8 x 18B blocks [d_g(2), qs_g(16)] -> Unit 0 = d[0..7](16B), Units 1..8 = qs[0..7](128B)
        b8 = b.reshape(n, kb, 8, 18)
        d16 = b8[:, :, :, :2].reshape(n, kb, 16)
        qs128 = b8[:, :, :, 2:].reshape(n, kb, 128)
        body = torch.cat([d16, qs128], dim=2).contiguous().view(torch.int32).reshape(
            n // ROWS, ROWS, kb, spec.words
        )
        return _pack_units_and_tail(body, spec), None

    if key == "IQ4_XS":
        # [d(2), scales_h(2), scales_l(4), qs(128)] -> Units 0..7 = qs(128B), Tail 32..33 = header(8B)
        hdr8 = b[:, :, :8]
        qs128 = b[:, :, 8:]
        body = torch.cat([qs128, hdr8], dim=2).contiguous().view(torch.int32).reshape(
            n // ROWS, ROWS, kb, spec.words
        )
        return _pack_units_and_tail(body, spec), None

    if key == "MXFP4":
        # 8 x 17B blocks [e_g(1), qs_g(16)] -> Units 0..7 = qs[0..7](128B), Tail 32..33 = e[0..7](8B)
        b8 = b.reshape(n, kb, 8, 17)
        e8 = b8[:, :, :, :1].reshape(n, kb, 8)
        if not allow_mxfp4_e255:
            _require(
                bool((e8 != 255).all()),
                "MXFP4: reserved E8M0 scale byte 255 (NaN in OCP MX float8_e8m0fnu) is rejected at wire pack",
            )
        qs128 = b8[:, :, :, 1:].reshape(n, kb, 128)
        body = torch.cat([qs128, e8], dim=2).contiguous().view(torch.int32).reshape(
            n // ROWS, ROWS, kb, spec.words
        )
        return _pack_units_and_tail(body, spec), None

    if key == "Q1_0":
        # 2 x 18B blocks [d_h(2), qs_h(16)] -> Units 0..1 = qs[0..1](32B), Tail 8 = [d0(2), d1(2)](4B)
        b2 = b.reshape(n, kb, 2, 18)
        d4 = b2[:, :, :, :2].reshape(n, kb, 4)
        qs32 = b2[:, :, :, 2:].reshape(n, kb, 32)
        body = torch.cat([qs32, d4], dim=2).contiguous().view(torch.int32).reshape(
            n // ROWS, ROWS, kb, spec.words
        )
        return _pack_units_and_tail(body, spec), None

    if spec.dscale_pos == "tail":
        body = b[:, :, :-2].contiguous().view(torch.int32).reshape(n // ROWS, ROWS, kb, spec.words)
        d_bytes = b[:, :, -2:].contiguous().view(torch.float16).reshape(n // ROWS, ROWS, kb)
        return _pack_units_and_tail(body, spec), d_bytes.transpose(1, 2).contiguous()

    if spec.dscale_pos == "head":
        d_bytes = b[:, :, :2].contiguous().view(torch.float16).reshape(n // ROWS, ROWS, kb)
        body = b[:, :, 2:].contiguous().view(torch.int32).reshape(n // ROWS, ROWS, kb, spec.words)
        return _pack_units_and_tail(body, spec), d_bytes.transpose(1, 2).contiguous()

    body = b.view(torch.int32).reshape(n // ROWS, ROWS, kb, spec.words)
    return _pack_units_and_tail(body, spec), None


def unpack_exact_to_blocks(
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    fmt_name: str,
) -> torch.Tensor:
    """Inverse of :func:`pack_exact_from_blocks` -> row-major uint8 blocks
    ``(N, (K // block_size) * block_bytes)``."""
    spec = get_exact_wire_spec(fmt_name)
    key = spec.name
    _require(
        wire.ndim == 3 and wire.dtype == torch.int32,
        f"{key}: expected 3D int32 wire, got {tuple(wire.shape)} {wire.dtype}",
    )
    rb, kb = int(wire.shape[0]), int(wire.shape[1])
    n, k = rb * ROWS, kb * CHUNK_K

    if key == "Q4_K":
        return q4k_exact_blocks(wire)

    if key == "IQ3_S":
        from ora_vllm.kernels.formats._specs import LATTICES, LatticeState

        _require(dscale is not None and dscale.dtype == torch.float16, "IQ3_S unpack requires fp16 dscale")
        fields = iq3s_exact_fields(wire, dscale)
        st = LatticeState(
            codes=fields["grid_idx"].to(torch.int16).reshape(n * kb, 64),
            sign=fields["sign"].to(torch.uint8).reshape(n * kb, 32),
            scale=fields["d"].float().reshape(n * kb),
            group_scale=fields["group_scale"].float().reshape(n * kb, 8),
            shape=(n, k),
        )
        return LATTICES["IQ3_S"].pack(st)["blocks"].reshape(n, kb * spec.bytes_per_256)

    body_u8 = _unpack_units_and_tail(wire, spec).contiguous().view(torch.uint8).reshape(n, kb, spec.words * 4)
    if key == "IQ4_NL":
        d16 = body_u8[:, :, :16].reshape(n, kb, 8, 2)
        qs128 = body_u8[:, :, 16:].reshape(n, kb, 8, 16)
        return torch.cat([d16, qs128], dim=3).contiguous().reshape(n, kb * spec.bytes_per_256)
    if key == "IQ4_XS":
        qs128 = body_u8[:, :, :128]
        hdr8 = body_u8[:, :, 128:]
        return torch.cat([hdr8, qs128], dim=2).contiguous().reshape(n, kb * spec.bytes_per_256)
    if key == "MXFP4":
        qs128 = body_u8[:, :, :128].reshape(n, kb, 8, 16)
        e8 = body_u8[:, :, 128:].reshape(n, kb, 8, 1)
        return torch.cat([e8, qs128], dim=3).contiguous().reshape(n, kb * spec.bytes_per_256)
    if key == "Q1_0":
        qs32 = body_u8[:, :, :32].reshape(n, kb, 2, 16)
        d4 = body_u8[:, :, 32:].reshape(n, kb, 2, 2)
        return torch.cat([d4, qs32], dim=3).contiguous().reshape(n, kb * spec.bytes_per_256)
    if spec.dscale_pos in ("tail", "head"):
        _require(dscale is not None and dscale.dtype == torch.float16, f"{key}: missing fp16 dscale")
        # View contiguous fp16 as uint8 before permuting so kb == 1 (K == 256) stays contiguous on dim -1.
        d_u8 = (
            dscale.contiguous()
            .view(torch.uint8)
            .reshape(rb, kb, ROWS, 2)
            .permute(0, 2, 1, 3)
            .reshape(n, kb, 2)
        )
        out = (
            torch.cat([body_u8, d_u8], dim=2).contiguous()
            if spec.dscale_pos == "tail"
            else torch.cat([d_u8, body_u8], dim=2).contiguous()
        )
    else:
        out = body_u8
    return out.reshape(n, kb * spec.bytes_per_256)


def _pack_moe_from_wire_fn(
    e_local: int,
    n: int,
    k: int,
    fmt_name: str,
    device: torch.device | str,
    expert_wire_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor | None]],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Preallocate ONE ``(E_local, N // 128, K // 256, words * 128)`` wire (and optional dscale)
    and write each expert directly in place from ``expert_wire_fn(e)``."""
    spec = get_exact_wire_spec(fmt_name)
    _require(e_local >= 1, f"{spec.name}: e_local must be >= 1, got {e_local}")
    _require(
        n > 0 and n % ROWS == 0 and k > 0 and k % CHUNK_K == 0,
        f"{spec.name}: need positive N % {ROWS} == 0 and K % {CHUNK_K} == 0, got ({n}, {k})",
    )
    dev = torch.device(device)
    rb, kb = n // ROWS, k // CHUNK_K
    wire = torch.empty((e_local, rb, kb, spec.words * ROWS), dtype=torch.int32, device=dev)
    dscale = (
        torch.empty((e_local, rb, kb, ROWS), dtype=torch.float16, device=dev)
        if spec.has_dscale
        else None
    )
    for e in range(e_local):
        w_e, ds_e = expert_wire_fn(e)
        wire[e].copy_(w_e)
        if dscale is not None:
            _require(ds_e is not None, f"{spec.name}: missing dscale for expert {e}")
            dscale[e].copy_(ds_e)
    return wire, dscale


def pack_moe_exact_wire_from_expert_fn(
    e_local: int,
    n: int,
    k: int,
    fmt_name: str,
    device: torch.device | str,
    expert_blocks_fn: Callable[[int], torch.Tensor],
    *,
    allow_mxfp4_e255: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Preallocate ONE ``(E_local, N // 128, K // 256, words * 128)`` wire (and optional dscale)
    and pack each expert directly in place from ``expert_blocks_fn(e)`` (1 resident weight copy
    after load; streaming conversion peak is ~1x exact_wire + 1 expert)."""
    spec = get_exact_wire_spec(fmt_name)
    return _pack_moe_from_wire_fn(
        e_local,
        n,
        k,
        spec.name,
        device,
        lambda e: pack_exact_from_blocks(
            expert_blocks_fn(e), spec.name, n, k, allow_mxfp4_e255=allow_mxfp4_e255
        ),
    )


def pack_moe_exact_wire(
    blocks: torch.Tensor,
    fmt_name: str,
    *,
    allow_mxfp4_e255: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack ``(E, N, (K // block_size) * block_bytes)`` (or 4D ``(E, N, K // block_size, block_bytes)``)
    uint8 GGML blocks into a preallocated ``(wire, dscale_or_None)`` written expert-by-expert
    (1 resident weight copy after load; conversion peak is ~1x raw input + 1x exact_wire, flattening
    4D inputs one expert at a time to avoid a full-tensor copy)."""
    spec = get_exact_wire_spec(fmt_name)
    _require(blocks.dtype == torch.uint8, f"{spec.name}: blocks must be uint8, got {blocks.dtype}")
    if blocks.ndim == 4:
        _require(
            int(blocks.shape[3]) == spec.block_bytes,
            f"{spec.name}: 4D blocks last dim {int(blocks.shape[3])} != block_bytes {spec.block_bytes}",
        )
        e_local, n = int(blocks.shape[0]), int(blocks.shape[1])
        row_bytes = int(blocks.shape[2]) * int(blocks.shape[3])

        def expert_fn(e: int) -> torch.Tensor:
            return blocks[e].reshape(n, row_bytes)
    elif blocks.ndim == 3:
        e_local, n, row_bytes = int(blocks.shape[0]), int(blocks.shape[1]), int(blocks.shape[2])

        def expert_fn(e: int) -> torch.Tensor:
            return blocks[e]
    else:
        raise ValueError(f"{spec.name}: expected 3D or 4D uint8 blocks, got {tuple(blocks.shape)}")
    _require(
        row_bytes > 0 and row_bytes % spec.bytes_per_256 == 0,
        f"{spec.name}: row_bytes={row_bytes} must be a positive multiple of {spec.bytes_per_256}",
    )
    k = (row_bytes // spec.bytes_per_256) * CHUNK_K
    return pack_moe_exact_wire_from_expert_fn(
        e_local,
        n,
        k,
        spec.name,
        blocks.device,
        expert_fn,
        allow_mxfp4_e255=allow_mxfp4_e255,
    )


_LUT_TABLE_LOCK = threading.Lock()
_LUT_TABLE_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_LUT_TABLE_FAST: dict[tuple[str, int], torch.Tensor | None] = {}
_LUT_TABLE_MISSING = object()


def get_format_table(fmt_name: str, device: torch.device | str) -> torch.Tensor | None:
    """Return the packed device LUT required by ``fmt_name``'s C++ trait (or ``None`` if not needed).

    Thread-safe and stream-safe: forbids lazy creation during CUDA graph capture and synchronizes the
    creating CUDA stream before publishing into the cache so any consumer stream or captured graph
    observes initialized bytes. Call :func:`prewarm_format_tables` at weight load before graph capture.
    Canonical format names (``spec.name``) with a concrete CUDA ``torch.device`` hit ``_LUT_TABLE_FAST``
    without taking ``_LUT_TABLE_LOCK``.
    """
    if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
        fast = _LUT_TABLE_FAST.get((fmt_name, device.index), _LUT_TABLE_MISSING)
        if fast is not _LUT_TABLE_MISSING:
            return fast  # type: ignore[return-value]
    spec = get_exact_wire_spec(fmt_name)
    if not spec.needs_table:
        if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
            _LUT_TABLE_FAST[(spec.name, device.index)] = None
        return None
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (spec.name, str(dev))
    with _LUT_TABLE_LOCK:
        cached = _LUT_TABLE_CACHE.get(key)
    if cached is not None:
        if dev.type == "cuda" and dev.index is not None:
            _LUT_TABLE_FAST[(spec.name, dev.index)] = cached
        return cached

    if dev.type == "cuda":
        with torch.cuda.device(dev):
            _require(
                not torch.cuda.is_current_stream_capturing(),
                f"Lazy LUT table creation for {spec.name} on {dev} is forbidden during CUDA graph capture; "
                "call prewarm_format_tables() before capture",
            )

    from ora_vllm.kernels.formats._specs import LATTICES, iq1_grid

    if spec.name in ("IQ3_S", "IQ3_XXS"):
        grid = LATTICES[spec.name].grid().round().to(torch.uint8).contiguous()
        tbl_cpu = grid.view(torch.int32).reshape(spec.table_entries).contiguous()
    elif spec.name in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
        grid = LATTICES[spec.name].grid().round().to(torch.int64)
        valid_lv = (grid == 8) | (grid == 25) | (grid == 43)
        _require(bool(valid_lv.all()), f"{spec.name}: unexpected grid level outside {{8, 25, 43}}")
        tbl_cpu = (
            grid.to(torch.uint8).contiguous().view(torch.int32).reshape(spec.table_entries, 2).contiguous()
        )
    elif spec.name in ("IQ1_S", "IQ1_M"):
        grid = iq1_grid().round().to(torch.int64)
        valid_lv = (grid == -1) | (grid == 0) | (grid == 1)
        _require(bool(valid_lv.all()), f"{spec.name}: unexpected ternary level outside {{-1, 0, +1}}")
        t = (grid + 1).to(torch.uint8)
        b0 = t[:, 0] | (t[:, 1] << 2) | (t[:, 2] << 4) | (t[:, 3] << 6)
        b1 = t[:, 4] | (t[:, 5] << 2) | (t[:, 6] << 4) | (t[:, 7] << 6)
        tbl_cpu = (
            torch.stack([b0, b1], dim=1)
            .contiguous()
            .view(torch.int16)
            .reshape(spec.table_entries)
            .contiguous()
        )
    else:  # pragma: no cover
        raise ValueError(f"Table builder not implemented for {spec.name}")

    if dev.type == "cuda":
        with torch.cuda.device(dev):
            tbl = tbl_cpu.to(device=dev, non_blocking=False).contiguous()
            torch.cuda.current_stream(dev).synchronize()
    else:
        tbl = tbl_cpu.to(device=dev, non_blocking=False).contiguous()
    with _LUT_TABLE_LOCK:
        cached = _LUT_TABLE_CACHE.setdefault(key, tbl)
        if dev.type == "cuda" and dev.index is not None:
            _LUT_TABLE_FAST[(spec.name, dev.index)] = cached
        return cached


def prewarm_format_tables(fmt_names: Iterable[str], device: torch.device | str) -> None:
    """Eagerly build and synchronize all LUTs needed by ``fmt_names`` on ``device`` before graph capture."""
    seen: set[str] = set()
    for name in fmt_names:
        key = get_exact_wire_spec(name).name
        if key not in seen:
            seen.add(key)
            get_format_table(key, device)


# -----------------------------------------------------------------------------
# Load-time checkpoint converters -> exact_wire (expert-by-expert, 1 resident copy)
# -----------------------------------------------------------------------------


def _humming_schema_reject_reason(weight_schema: Any) -> str | None:
    """Return a diagnostic reason when a ``HummingWeightSchema`` / ``LayerConfig`` cannot convert
    losslessly to exact_wire."""
    from humming.config import WeightScale2Type

    if getattr(weight_schema, "weight_scale_2_type", None) not in (None, WeightScale2Type.NONE):
        return (
            f"exact_wire does not support secondary scales "
            f"(weight_scale_2_type={weight_schema.weight_scale_2_type!r})"
        )
    if getattr(weight_schema, "hadamard_block_size", 0) not in (0, 1, None):
        return (
            f"exact_wire does not support Hadamard-transformed weights "
            f"(hadamard_block_size={weight_schema.hadamard_block_size!r})"
        )
    if (
        getattr(weight_schema, "use_qtip_trellis", False)
    ):
        return "exact_wire does not serve QTIP/custom-trellis wires"
    if weight_schema.use_lattice_grid and not getattr(weight_schema, "use_lattice_scale", False):
        return (
            "exact_wire cannot convert legacy expanded_scales=True lattice/IQ1 checkpoints: "
            "the GGUF superblock scale hierarchy was already collapsed to float16/bf16"
        )
    if (
        weight_schema.use_lattice_grid
        and int(weight_schema.lattice_format) in (6, 7)
        and not getattr(weight_schema, "use_lattice_tight", False)
    ):
        return "exact_wire cannot convert legacy expanded_scales=True non-tight IQ1 checkpoints"
    if getattr(weight_schema, "use_iq4_lut", False):
        return (
            "exact_wire cannot convert collapsed iq4_block() / LUT-wire checkpoints "
            "(IQ4_XS sub-scales are lossily folded and IQ4_NL vs IQ4_XS is indistinguishable)"
        )
    return None


def resolve_humming_fields_exact_wire_format(obj: Any) -> str | None:
    """Single source of truth mapping a ``HummingWeightSchema`` or ``LayerConfig``/``HummingLayerMeta``
    to its lossless GGUF exact_wire label, or ``None``."""
    from humming import dtypes
    from humming.config import WeightScaleType

    from ora_vllm.kernels.formats.gguf.labels import KQUANT_LABELS, LATTICE_LABELS

    if _humming_schema_reject_reason(obj) is not None:
        return None
    if obj.use_kquant_scale:
        if not obj.has_zero_point or obj.weight_scale_group_size != 32:
            return None
        return KQUANT_LABELS.get(int(obj.b_dtype.num_bits))
    if obj.use_lattice_grid:
        return LATTICE_LABELS.get(int(obj.lattice_format))
    if (
        obj.b_dtype == dtypes.float4e2m1
        and obj.bs_dtype == dtypes.float8e8m0
        and obj.weight_scale_group_size == 32
        and obj.weight_scale_type == WeightScaleType.GROUP
        and not obj.has_zero_point
    ):
        return "MXFP4"
    return None


def resolve_checkpoint_exact_wire_format(weight_schema: Any) -> str | None:
    """Return the canonical exact_wire label when ``weight_schema`` is a production
    checkpoint schema loaded by vLLM + ``loader.py`` that converts losslessly to exact_wire, or
    ``None`` for unsupported / raw multi-stream GGUF sidecar / legacy schemas."""
    from humming.schema.gpt_oss_mxfp4 import GptOssMxfp4WeightSchema
    from humming.schema.humming import HummingWeightSchema
    from humming.schema.mxfp4 import Mxfp4WeightSchema

    from ora_vllm.kernels.formats.schemas import ModeloptBlockQuantWeightSchema

    if isinstance(weight_schema, ModeloptBlockQuantWeightSchema):
        key = weight_schema.block_format.upper()
        return key if key in EXACT_WIRE_SPECS else None
    if type(weight_schema) in (Mxfp4WeightSchema, GptOssMxfp4WeightSchema):
        return "MXFP4"
    if isinstance(weight_schema, HummingWeightSchema):
        return resolve_humming_fields_exact_wire_format(weight_schema)
    return None


def _unpack_packed_bits(packed: torch.Tensor, num_bits: int, shape_k: int) -> torch.Tensor:
    """Inverse of humming's ``pack_weight`` (32-element LSB-first slabs -> ``(N, K)`` int64).
    Works identically on CPU and CUDA."""
    n = int(packed.shape[0])
    _require(shape_k % 32 == 0, f"shape_k={shape_k} must be a multiple of 32")
    expected_words = (shape_k * num_bits) // 32
    _require(
        packed.ndim == 2 and packed.dtype == torch.int32 and int(packed.shape[1]) == expected_words,
        f"expected ({n}, {expected_words}) int32 packed {num_bits}-bit weight, "
        f"got {tuple(packed.shape)} {packed.dtype}",
    )
    slabs = shape_k // 32
    w = packed.contiguous().reshape(n, slabs, num_bits).to(torch.int64) & 0xFFFFFFFF
    w_pad = torch.cat([w, torch.zeros((n, slabs, 1), dtype=torch.int64, device=w.device)], dim=2)
    mask = (1 << num_bits) - 1
    out = torch.empty((n, slabs, 32), dtype=torch.int64, device=w.device)
    for i in range(32):
        pos = i * num_bits
        wi = pos // 32
        bo = pos % 32
        both = w_pad[:, :, wi] | (w_pad[:, :, wi + 1] << 32)
        out[:, :, i] = (both >> bo) & mask
    return out.reshape(n, shape_k)


def _blocks_from_compressed_kquant(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    label: str,
    n: int,
    k: int,
) -> torch.Tensor:
    from ora_vllm.kernels.formats._specs import KQUANTS
    from ora_vllm.kernels.formats.schemas import pack_kquant_sidecar_to_blocks

    fmt = KQUANTS[label]
    codes = _unpack_packed_bits(weight, fmt.bits, k)
    entries = weight_scale.to(torch.int32) & 0xFFFF
    if fmt.group_size == 16:
        b = torch.stack([entries & 0xFF, (entries >> 8) & 0xFF], dim=-1).reshape(n, k // 16)
        if fmt.symmetric:
            gsq = b.to(torch.uint8).view(torch.int8)
            gzq = None
        else:
            gsq = (b & 0xF).to(torch.uint8)
            gzq = ((b >> 4) & 0xF).to(torch.uint8)
    else:
        gsq = (entries & 0xFF).to(torch.uint8)
        gzq = ((entries >> 8) & 0xFF).to(torch.uint8)

    if fmt.symmetric:
        qweight = (codes - (1 << (fmt.bits - 1))).to(torch.int8)
        sidecar = {
            "qweight": qweight,
            "super_group_scale": zero_point.contiguous().view(torch.float16),
            "group_scale_quant": gsq,
        }
    else:
        zp = zero_point.to(torch.int64) & 0xFFFFFFFF
        sidecar = {
            "qweight": codes.to(torch.uint8),
            "super_group_scale": (zp & 0xFFFF).to(torch.int16).view(torch.float16),
            "group_scale_quant": gsq,
            "super_group_zero": ((zp >> 16) & 0xFFFF).to(torch.int16).view(torch.float16),
            "group_zero_quant": gzq,
        }
    return pack_kquant_sidecar_to_blocks(label, sidecar).reshape(n, -1).contiguous()


def _blocks_from_compressed_lattice(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    label: str,
    tight: bool,
    n: int,
    k: int,
) -> torch.Tensor:
    raise ValueError(f"legacy compressed lattice layout for {label!r} is unsupported")


def _blocks_from_tight_iq1(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    label: str,
    n: int,
    k: int,
) -> torch.Tensor:
    raise ValueError(f"legacy tight IQ1 layout for {label!r} is unsupported")


def _blocks_from_hf_mxfp4(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    n: int,
    k: int,
) -> torch.Tensor:
    """Convert HF-layout MXFP4 ``(N, K // 2)`` uint8 (or ``(N, K // 8)`` int32 view) +
    E8M0 ``(N, K // 32)`` uint8/float8_e8m0fnu to native GGUF ``block_mxfp4``
    ``(N, (K // 32) * 17)`` uint8."""
    nb = k // 32
    _require(
        weight.ndim == 2 and weight.dtype in (torch.uint8, torch.int32),
        f"MXFP4: expected 2D weight with dtype uint8 or int32, got {weight.dtype} {tuple(weight.shape)}",
    )
    exp_w_shape = (n, k // 2) if weight.dtype == torch.uint8 else (n, k // 8)
    _require(
        tuple(weight.shape) == exp_w_shape,
        f"MXFP4: expected weight shape {exp_w_shape} for {weight.dtype}, got {tuple(weight.shape)}",
    )
    e8m0_dtypes = (torch.uint8,) + (
        (torch.float8_e8m0fnu,) if hasattr(torch, "float8_e8m0fnu") else ()
    )
    _require(
        weight_scale.ndim == 2
        and weight_scale.dtype in e8m0_dtypes
        and tuple(weight_scale.shape) == (n, nb),
        f"MXFP4: expected 2D weight_scale {(n, nb)} with dtype in {e8m0_dtypes}, "
        f"got {weight_scale.dtype} {tuple(weight_scale.shape)}",
    )
    w_u8 = weight.contiguous().view(torch.uint8).reshape(n, nb, 16)
    # HF byte j' pairs (2j', 2j'+1) -> natural order -> GGUF byte j pairs (j, j+16).
    codes = torch.stack([w_u8 & 0x0F, (w_u8 >> 4) & 0x0F], dim=-1).reshape(n, nb, 32)
    qs = (codes[..., :16] | (codes[..., 16:] << 4)).to(torch.uint8)
    e = weight_scale.contiguous().view(torch.uint8).reshape(n, nb, 1)
    return torch.cat([e, qs], dim=-1).reshape(n, nb * 17).contiguous()


def _pack_2d_exact_wire_from_non_modelopt(
    weight_schema: Any,
    fmt_name: str,
    w: torch.Tensor,
    ws: torch.Tensor,
    zp: torch.Tensor | None,
    shape_n: int,
    shape_k: int,
    *,
    allow_mxfp4_e255: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Single shared 2D ``(shape_n, shape_k)`` non-ModelOpt checkpoint -> exact_wire converter
    used by both MoE (per expert) and dense (per ``ROW_CHUNK`` slice).

    Validates all source plane K dimensions explicitly so compressed Q4_K / tight IQ3_S converters
    never silently broadcast a mismatched K dimension.
    """
    from humming.schema.gpt_oss_mxfp4 import GptOssMxfp4WeightSchema
    from humming.schema.humming import HummingWeightSchema
    from humming.schema.mxfp4 import Mxfp4WeightSchema

    spec = get_exact_wire_spec(fmt_name)
    kb = shape_k // CHUNK_K
    exp_wire_shape = (shape_n // ROWS, kb, spec.words * ROWS)
    exp_ds_shape = (shape_n // ROWS, kb, ROWS)

    if type(weight_schema) in (Mxfp4WeightSchema, GptOssMxfp4WeightSchema) or (
        isinstance(weight_schema, HummingWeightSchema)
        and not weight_schema.use_kquant_scale
        and not weight_schema.use_lattice_grid
        and fmt_name == "MXFP4"
    ):
        blocks = _blocks_from_hf_mxfp4(w, ws, shape_n, shape_k)
        w_out, ds_out = pack_exact_from_blocks(
            blocks, fmt_name, shape_n, shape_k, allow_mxfp4_e255=allow_mxfp4_e255
        )
    elif isinstance(weight_schema, HummingWeightSchema):
        _require(zp is not None, f"{spec.name}: missing zero_point plane")
        if weight_schema.use_kquant_scale:
            exp_zp_dtype = torch.int32 if weight_schema.kquant_has_min else torch.int16
            _require(
                w.dtype == torch.int32 and ws.dtype == torch.int16 and zp.dtype == exp_zp_dtype,
                f"{spec.name}: expected dtypes (int32, int16, {exp_zp_dtype}), "
                f"got ({w.dtype}, {ws.dtype}, {zp.dtype})",
            )
            if fmt_name == "Q4_K":
                _require(
                    w.ndim == 2
                    and tuple(w.shape) == (shape_n, shape_k // 8)
                    and ws.ndim == 2
                    and tuple(ws.shape) == (shape_n, shape_k // 32)
                    and zp.ndim == 2
                    and tuple(zp.shape) == (shape_n, kb),
                    f"Q4_K: expected compressed planes ({shape_n}, {shape_k // 8}), "
                    f"({shape_n}, {shape_k // 32}), ({shape_n}, {kb}); got "
                    f"{tuple(w.shape)}, {tuple(ws.shape)}, {tuple(zp.shape)}",
                )
                w_out, ds_out = q4k_exact_from_compressed(w, ws, zp), None
            else:
                blocks = _blocks_from_compressed_kquant(w, ws, zp, fmt_name, shape_n, shape_k)
                w_out, ds_out = pack_exact_from_blocks(
                    blocks, fmt_name, shape_n, shape_k, allow_mxfp4_e255=allow_mxfp4_e255
                )
        elif weight_schema.use_lattice_grid:
            exp_zp_dtype = (
                torch.int64
                if (bool(weight_schema.use_lattice_tight) and int(weight_schema.lattice_format) == 7)
                else torch.int16
            )
            _require(
                w.dtype == torch.int32 and ws.dtype == torch.int16 and zp.dtype == exp_zp_dtype,
                f"{spec.name}: expected dtypes (int32, int16, {exp_zp_dtype}), "
                f"got ({w.dtype}, {ws.dtype}, {zp.dtype})",
            )
            if int(weight_schema.lattice_format) in (6, 7):
                blocks = _blocks_from_tight_iq1(w, ws, zp, fmt_name, shape_n, shape_k)
                w_out, ds_out = pack_exact_from_blocks(
                    blocks, fmt_name, shape_n, shape_k, allow_mxfp4_e255=allow_mxfp4_e255
                )
            elif fmt_name == "IQ3_S" and bool(weight_schema.use_lattice_tight):
                _require(
                    w.ndim == 2
                    and tuple(w.shape) == (shape_n, (shape_k * 3) // 32)
                    and ws.ndim == 2
                    and tuple(ws.shape) == (shape_n, shape_k // 32)
                    and zp.ndim == 2
                    and tuple(zp.shape) == (shape_n, kb),
                    f"IQ3_S: expected tight planes ({shape_n}, {(shape_k * 3) // 32}), "
                    f"({shape_n}, {shape_k // 32}), ({shape_n}, {kb}); got "
                    f"{tuple(w.shape)}, {tuple(ws.shape)}, {tuple(zp.shape)}",
                )
                w_out, ds_out = iq3s_exact_from_tight(w, ws, zp)
            else:
                blocks = _blocks_from_compressed_lattice(
                    w, ws, zp, fmt_name, bool(weight_schema.use_lattice_tight), shape_n, shape_k
                )
                w_out, ds_out = pack_exact_from_blocks(
                    blocks, fmt_name, shape_n, shape_k, allow_mxfp4_e255=allow_mxfp4_e255
                )
        else:
            raise ValueError(
                f"Unsupported checkpoint conversion for {type(weight_schema).__name__} ({fmt_name})"
            )
    else:
        raise ValueError(
            f"Unsupported checkpoint conversion for {type(weight_schema).__name__} ({fmt_name})"
        )

    _require(
        tuple(w_out.shape) == exp_wire_shape,
        f"{spec.name}: packed wire shape {tuple(w_out.shape)} != expected {exp_wire_shape}",
    )
    if spec.has_dscale:
        _require(
            ds_out is not None and tuple(ds_out.shape) == exp_ds_shape,
            f"{spec.name}: packed dscale shape {None if ds_out is None else tuple(ds_out.shape)} "
            f"!= expected {exp_ds_shape}",
        )
    else:
        _require(ds_out is None, f"{spec.name}: unexpected dscale tensor")
    return w_out, ds_out


def pack_moe_exact_wire_from_checkpoint(
    weight_schema: Any,
    tensors: dict[str, torch.Tensor],
    shape_n: int,
    shape_k: int,
    *,
    allow_mxfp4_e255: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert per-expert checkpoint tensors described by ``weight_schema`` directly into
    ONE preallocated exact_wire ``(wire, dscale)`` expert-by-expert (1 resident weight copy after
    load; conversion peak is ~1x raw input + 1x exact_wire).

    Fails loudly with ``ValueError`` on unsupported schemas, raw unpacked GGUF sidecars, secondary
    scales, Hadamard weights, legacy ``expanded_scales=True`` / ``iq4_block()`` wires, or shape
    mismatches against ``(shape_n, shape_k)``.
    """
    from humming.schema.humming import HummingWeightSchema

    from ora_vllm.kernels.formats.schemas import ModeloptBlockQuantWeightSchema

    if isinstance(weight_schema, HummingWeightSchema):
        reason = _humming_schema_reject_reason(weight_schema)
        if reason is not None:
            raise ValueError(reason)

    fmt_name = resolve_checkpoint_exact_wire_format(weight_schema)
    if fmt_name is None:
        raise ValueError(
            f"weight_schema {type(weight_schema).__name__} is not a lossless exact_wire schema"
        )

    spec = get_exact_wire_spec(fmt_name)
    _require(
        shape_n > 0 and shape_n % ROWS == 0 and shape_k > 0 and shape_k % CHUNK_K == 0,
        f"{spec.name}: need positive shape_n % {ROWS} == 0 and shape_k % {CHUNK_K} == 0, "
        f"got ({shape_n}, {shape_k})",
    )

    if isinstance(weight_schema, ModeloptBlockQuantWeightSchema):
        w = tensors["weight"]
        exp_row_bytes = (shape_k // CHUNK_K) * spec.bytes_per_256
        if w.ndim == 3:
            _require(
                int(w.shape[1]) == shape_n and int(w.shape[2]) == exp_row_bytes,
                f"{spec.name}: ModelOpt weight shape {tuple(w.shape)} does not match "
                f"(E, {shape_n}, {exp_row_bytes}) for ({shape_n}, {shape_k})",
            )
        elif w.ndim == 4:
            exp_blocks = shape_k // spec.block_size
            _require(
                int(w.shape[1]) == shape_n
                and int(w.shape[2]) == exp_blocks
                and int(w.shape[3]) == spec.block_bytes,
                f"{spec.name}: ModelOpt 4D weight shape {tuple(w.shape)} does not match "
                f"(E, {shape_n}, {exp_blocks}, {spec.block_bytes}) for ({shape_n}, {shape_k})",
            )
        else:
            raise ValueError(f"{spec.name}: expected 3D or 4D ModelOpt weight, got shape {tuple(w.shape)}")
        return pack_moe_exact_wire(w, fmt_name, allow_mxfp4_e255=allow_mxfp4_e255)

    w = tensors["weight"]
    ws = tensors["weight_scale"]
    zp = tensors.get("zero_point")
    e_local = int(w.shape[0])
    return _pack_moe_from_wire_fn(
        e_local,
        shape_n,
        shape_k,
        fmt_name,
        w.device,
        lambda e: _pack_2d_exact_wire_from_non_modelopt(
            weight_schema,
            fmt_name,
            w[e],
            ws[e],
            None if zp is None else zp[e],
            shape_n,
            shape_k,
            allow_mxfp4_e255=allow_mxfp4_e255,
        ),
    )


def _slice_pad_rows_zero(t: torch.Tensor, r0: int, r1: int, valid_n: int) -> torch.Tensor:
    """Return ``t[r0:r1]`` zero-padded along dim 0 when ``r1 > valid_n`` (without copying full ``t``)."""
    live_end = min(valid_n, r1)
    live_rows = max(0, live_end - r0)
    if live_rows == (r1 - r0):
        return t[r0:r1]
    out = torch.zeros((r1 - r0, *t.shape[1:]), dtype=t.dtype, device=t.device)
    if live_rows > 0:
        out[:live_rows].copy_(t[r0:live_end])
    return out


def pack_exact_from_blocks_chunked(
    blocks: torch.Tensor,
    fmt_name: str,
    valid_n: int,
    shape_k: int,
    wire_n: int | None = None,
    *,
    allow_mxfp4_e255: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack row-major GGML block bytes ``(valid_n, ...)`` into a single preallocated dense
    ``(wire_n // 128, shape_k // 256, words * 128)`` wire (and optional dscale) in ``ROW_CHUNK``
    slices, zero-padding only the tail rows ``[valid_n, wire_n)`` when ``wire_n > valid_n``."""
    spec = get_exact_wire_spec(fmt_name)
    target_n = valid_n if wire_n is None else int(wire_n)
    _require(
        valid_n > 0
        and target_n >= valid_n
        and target_n % ROWS == 0
        and shape_k > 0
        and shape_k % CHUNK_K == 0,
        f"{spec.name}: need 0 < valid_n <= wire_n, wire_n % {ROWS} == 0, shape_k % {CHUNK_K} == 0; "
        f"got valid_n={valid_n}, wire_n={target_n}, shape_k={shape_k}",
    )
    _require(blocks.dtype == torch.uint8, f"{spec.name}: blocks must be uint8, got {blocks.dtype}")
    kb = shape_k // CHUNK_K
    exp_row_bytes = kb * spec.bytes_per_256
    if blocks.ndim == 3:
        exp_blocks = shape_k // spec.block_size
        _require(
            int(blocks.shape[0]) == valid_n
            and int(blocks.shape[1]) == exp_blocks
            and int(blocks.shape[2]) == spec.block_bytes,
            f"{spec.name}: 3D blocks shape {tuple(blocks.shape)} "
            f"!= ({valid_n}, {exp_blocks}, {spec.block_bytes})",
        )
        b2d = blocks.reshape(valid_n, exp_row_bytes)
    else:
        _require(
            blocks.ndim == 2 and int(blocks.shape[0]) == valid_n and int(blocks.shape[1]) == exp_row_bytes,
            f"{spec.name}: 2D blocks shape {tuple(blocks.shape)} != ({valid_n}, {exp_row_bytes})",
        )
        b2d = blocks

    if target_n <= ROW_CHUNK and target_n == valid_n:
        return pack_exact_from_blocks(b2d, spec.name, target_n, shape_k, allow_mxfp4_e255=allow_mxfp4_e255)

    wire = torch.empty((target_n // ROWS, kb, spec.words * ROWS), dtype=torch.int32, device=b2d.device)
    dscale = (
        torch.empty((target_n // ROWS, kb, ROWS), dtype=torch.float16, device=b2d.device)
        if spec.has_dscale
        else None
    )
    for r0 in range(0, target_n, ROW_CHUNK):
        r1 = min(target_n, r0 + ROW_CHUNK)
        chunk = _slice_pad_rows_zero(b2d, r0, r1, valid_n)
        w_c, ds_c = pack_exact_from_blocks(
            chunk, spec.name, r1 - r0, shape_k, allow_mxfp4_e255=allow_mxfp4_e255
        )
        wire[r0 // ROWS : r1 // ROWS].copy_(w_c)
        if dscale is not None:
            _require(ds_c is not None, f"{spec.name}: missing dscale for rows [{r0}, {r1})")
            dscale[r0 // ROWS : r1 // ROWS].copy_(ds_c)
    return wire, dscale


def pack_dense_exact_wire_from_checkpoint(
    weight_schema: Any,
    tensors: dict[str, torch.Tensor],
    valid_n: int,
    shape_k: int,
    wire_n: int | None = None,
    *,
    allow_mxfp4_e255: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert dense checkpoint tensors described by ``weight_schema`` directly into ONE
    exact_wire ``(wire, dscale)`` of physical row width ``wire_n`` (multiple of 128, >= ``valid_n``).

    Zero-pads only tail rows ``[valid_n, wire_n)`` across every required tensor plane (including
    compressed Q4_K and tight IQ3_S) in ``ROW_CHUNK`` slices so peak memory stays bounded even on
    large ``ParallelLMHead`` vocab tables.
    """
    from humming.schema.humming import HummingWeightSchema

    from ora_vllm.kernels.formats.schemas import ModeloptBlockQuantWeightSchema

    if isinstance(weight_schema, HummingWeightSchema):
        reason = _humming_schema_reject_reason(weight_schema)
        if reason is not None:
            raise ValueError(reason)

    fmt_name = resolve_checkpoint_exact_wire_format(weight_schema)
    if fmt_name is None:
        raise ValueError(
            f"weight_schema {type(weight_schema).__name__} is not a lossless exact_wire schema"
        )

    spec = get_exact_wire_spec(fmt_name)
    target_n = valid_n if wire_n is None else int(wire_n)
    _require(
        valid_n > 0
        and target_n >= valid_n
        and target_n % ROWS == 0
        and shape_k > 0
        and shape_k % CHUNK_K == 0,
        f"{spec.name}: need 0 < valid_n <= wire_n, wire_n % {ROWS} == 0, shape_k % {CHUNK_K} == 0; "
        f"got valid_n={valid_n}, wire_n={target_n}, shape_k={shape_k}",
    )

    w = tensors["weight"]
    if isinstance(weight_schema, ModeloptBlockQuantWeightSchema):
        return pack_exact_from_blocks_chunked(
            w, fmt_name, valid_n, shape_k, target_n, allow_mxfp4_e255=allow_mxfp4_e255
        )

    _require(
        int(w.shape[0]) in (valid_n, target_n),
        f"{spec.name}: dense weight row dim {int(w.shape[0])} "
        f"does not match valid_n={valid_n} or wire_n={target_n}",
    )
    src_n = int(w.shape[0])
    ws = tensors["weight_scale"]
    _require(int(ws.shape[0]) == src_n, f"{spec.name}: weight_scale row dim {int(ws.shape[0])} != {src_n}")
    zp = tensors.get("zero_point")
    if zp is not None:
        _require(int(zp.shape[0]) == src_n, f"{spec.name}: zero_point row dim {int(zp.shape[0])} != {src_n}")
    kb = shape_k // CHUNK_K

    wire = torch.empty((target_n // ROWS, kb, spec.words * ROWS), dtype=torch.int32, device=w.device)
    dscale = (
        torch.empty((target_n // ROWS, kb, ROWS), dtype=torch.float16, device=w.device)
        if spec.has_dscale
        else None
    )

    # Always clamp live rows to ``valid_n`` (not ``src_n``) so pre-padded checkpoint rows
    # ``[valid_n, wire_n)`` (including reserved MXFP4 byte-255 poison) are zeroed deterministically.
    for r0 in range(0, target_n, ROW_CHUNK):
        r1 = min(target_n, r0 + ROW_CHUNK)
        chunk_rows = r1 - r0
        w_c, ds_c = _pack_2d_exact_wire_from_non_modelopt(
            weight_schema,
            fmt_name,
            _slice_pad_rows_zero(w, r0, r1, valid_n),
            _slice_pad_rows_zero(ws, r0, r1, valid_n),
            None if zp is None else _slice_pad_rows_zero(zp, r0, r1, valid_n),
            chunk_rows,
            shape_k,
            allow_mxfp4_e255=allow_mxfp4_e255,
        )
        wire[r0 // ROWS : r1 // ROWS].copy_(w_c)
        if dscale is not None:
            _require(ds_c is not None, f"{spec.name}: missing dscale for rows [{r0}, {r1})")
            dscale[r0 // ROWS : r1 // ROWS].copy_(ds_c)
    return wire, dscale
