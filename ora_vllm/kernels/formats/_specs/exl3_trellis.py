"""Public ExLlamaV3 procedural trellis codebooks and bit-stream transforms.

Implements the MIT-licensed ExLlamaV3 procedural codebooks (``3inst``, ``mcg``,
``mul1``) and 16x16 tile bit-stream packing primitives across all 11 supported
rates (integer ``K in 1..8`` and fractional ``K in {1.5, 2.5, 3.5}``).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

EXL3_TILE = 16
TRELLIS_STATE_BITS = 16
EXL3_CODEBOOKS: tuple[str, ...] = ("3inst", "mcg", "mul1")
EXL3_CODEBOOK_IDS: dict[str, int] = {"3inst": 1, "mcg": 2, "mul1": 3}
TRELLIS_CODEBOOK_IDS: dict[str, int] = EXL3_CODEBOOK_IDS

# Public ExLlamaV3 codebook.cuh hash constants
_INST3_MULT = 89226354
_INST3_ADD = 64248484
_MCG_MULT = 0xCBAC1FED
_MUL1_MULT = 0x83DCD12D
_MUL1_BYTESUM_BIAS = 0x6400
_MUL1_K_INV_BITS = 0x1EEE  # fp16 1/147.7
_MUL1_K_BIAS_BITS = 0xC931  # fp16 -10.39
_HALVES_MASK = 0x8FFF8FFF
_HALVES_XOR = 0x3B603B60

# Public ExLlamaV3 frac_k width pattern: D(i) = floor(K) + bit(i % 16)
FRAC_MASK = 0xAAAA


def trellis_words_per_tile(bpw: float) -> int:
    """Return uint16 word count per 16x16 tile at ``bpw`` bits per weight."""
    words = EXL3_TILE * EXL3_TILE * bpw / TRELLIS_STATE_BITS
    if not float(words).is_integer():
        raise ValueError(f"bitrate {bpw}: tile is not a whole number of uint16 words")
    return int(words)


def trellis_codebook_lut(codebook: str, device: Any = None) -> Tensor:
    """Return ``(65536,)`` float16 decode table matching ExLlamaV3 CUDA decode bit-for-bit."""
    if codebook not in EXL3_CODEBOOK_IDS:
        raise NotImplementedError(
            f"unsupported EXL3 procedural codebook {codebook!r}; supported: {EXL3_CODEBOOKS}"
        )
    s = torch.arange(65536, dtype=torch.int64, device=device)
    if codebook == "3inst":
        x = (s * _INST3_MULT + _INST3_ADD) & 0xFFFFFFFF
    elif codebook == "mcg":
        x = (s * _MCG_MULT) & 0xFFFFFFFF
    else:
        x = (s * _MUL1_MULT) & 0xFFFFFFFF

    def _u16_to_f64(bits: Tensor) -> Tensor:
        return bits.to(torch.uint16).view(torch.float16).to(torch.float64)

    if codebook in ("3inst", "mcg"):
        t = (x & _HALVES_MASK) ^ _HALVES_XOR
        return (_u16_to_f64(t & 0xFFFF) + _u16_to_f64(t >> 16)).to(torch.float16)

    bytesum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24)
    h = _u16_to_f64(bytesum + _MUL1_BYTESUM_BIAS)
    k_inv = _u16_to_f64(torch.tensor([_MUL1_K_INV_BITS], device=device))
    k_bias = _u16_to_f64(torch.tensor([_MUL1_K_BIAS_BITS], device=device))
    return (h * k_inv + k_bias).to(torch.float16)


def stream_words(trellis: Tensor) -> Tensor:
    """Convert stored int16 ``(..., 16*K)`` trellis into MSB-first uint16 int64 words."""
    *lead, w = trellis.shape
    words = trellis.contiguous().view(torch.uint16).to(torch.int64)
    return words.reshape(*lead, w // 2, 2).flip(-1).reshape(*lead, w)


def trellis_words(words: Tensor) -> Tensor:
    """Inverse of ``stream_words``: MSB-first int64 words -> stored int16 trellis."""
    *lead, w = words.shape
    swapped = words.reshape(*lead, w // 2, 2).flip(-1).reshape(*lead, w)
    return swapped.to(torch.uint16).contiguous().view(torch.int16)


def rotate_stream(words: Tensor, rate: int) -> Tensor:
    """Rotate each tile's ``256*rate``-bit stream right by ``16 - rate`` bits."""
    prev = torch.roll(words, 1, dims=-1)
    return ((prev << rate) | (words >> (TRELLIS_STATE_BITS - rate))) & 0xFFFF


def unrotate_stream(words: Tensor, rate: int) -> Tensor:
    """Inverse of ``rotate_stream``: rotate left by ``16 - rate`` bits."""
    nxt = torch.roll(words, -1, dims=-1)
    return ((words << (TRELLIS_STATE_BITS - rate)) | (nxt >> rate)) & 0xFFFF


def decode_states(words: Tensor, rate: int) -> Tensor:
    """Extract 256 16-bit trellis states from rotated stream words ``(..., 16*rate)``."""
    w = TRELLIS_STATE_BITS * rate
    bitpos = torch.arange(EXL3_TILE * EXL3_TILE, device=words.device) * rate
    j0 = bitpos // TRELLIS_STATE_BITS
    off = bitpos % TRELLIS_STATE_BITS
    pair = (words[..., j0] << TRELLIS_STATE_BITS) | words[..., (j0 + 1) % w]
    return (pair >> (TRELLIS_STATE_BITS - off)) & 0xFFFF


def pack_states(states: Tensor, rate: int) -> Tensor:
    """Inverse of ``decode_states``: 256 16-bit states -> rotated MSB-first stream words."""
    *lead, n = states.shape
    if n != EXL3_TILE * EXL3_TILE:
        raise ValueError(f"expected 256 states per tile, got {n}")
    shifts = TRELLIS_STATE_BITS - 1 - torch.arange(rate, device=states.device)
    bits = (states.to(torch.int64).unsqueeze(-1) >> shifts) & 1
    stream = bits.reshape(*lead, TRELLIS_STATE_BITS * rate, TRELLIS_STATE_BITS)
    weights = 1 << (TRELLIS_STATE_BITS - 1 - torch.arange(TRELLIS_STATE_BITS, device=states.device))
    return (stream * weights).sum(-1)


def frac_widths(ka: int, mask: int = FRAC_MASK, device: Any = None) -> Tensor:
    """Per-weight bit width ``D(i) = ka + bit(i % 16)`` for fractional half-K rates."""
    i = torch.arange(EXL3_TILE * EXL3_TILE, device=device)
    return ka + ((mask >> (i & 15)) & 1)


def frac_ends(ka: int, mask: int = FRAC_MASK, device: Any = None) -> Tensor:
    """Cumulative bit end positions of the 256 weights in a fractional half-K tile."""
    return frac_widths(ka, mask, device).cumsum(0)


def decode_states_frac(words: Tensor, ka: int, mask: int = FRAC_MASK) -> Tensor:
    """Extract 256 16-bit states from unrotated fractional-rate stream words ``(..., W)``."""
    *lead, w = words.shape
    ring = w * TRELLIS_STATE_BITS
    shifts = torch.arange(TRELLIS_STATE_BITS - 1, -1, -1, device=words.device)
    bits = ((words.unsqueeze(-1) >> shifts) & 1).reshape(*lead, ring)
    ends = frac_widths(ka, mask, words.device).cumsum(0)
    idx = (
        ends.unsqueeze(-1) - TRELLIS_STATE_BITS + torch.arange(TRELLIS_STATE_BITS, device=words.device)
    ) % ring
    weights = 1 << shifts
    return (bits[..., idx] * weights).sum(-1)


def pack_states_frac(states: Tensor, ka: int, mask: int = FRAC_MASK) -> Tensor:
    """Inverse of ``decode_states_frac``: 256 16-bit states -> unrotated stream words."""
    *lead, n = states.shape
    if n != EXL3_TILE * EXL3_TILE:
        raise ValueError(f"expected 256 states per tile, got {n}")
    dev = states.device
    widths = frac_widths(ka, mask, dev)
    ends = widths.cumsum(0)
    total = int(ends[-1].item())
    if total % TRELLIS_STATE_BITS != 0:
        raise ValueError(f"fractional tile bit count {total} is not a multiple of 16")
    w = total // TRELLIS_STATE_BITS
    bits = torch.zeros((*lead, total), dtype=torch.int64, device=dev)
    starts = ends - widths
    for i in range(n):
        d = int(widths[i].item())
        s0 = int(starts[i].item())
        for b in range(d):
            bits[..., s0 + b] = (states[..., i].to(torch.int64) >> (d - 1 - b)) & 1
    shifts = torch.arange(TRELLIS_STATE_BITS - 1, -1, -1, device=dev)
    return (bits.reshape(*lead, w, TRELLIS_STATE_BITS) * (1 << shifts)).sum(-1)
