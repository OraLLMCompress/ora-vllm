"""Public llama.cpp GGUF format descriptors, grids, and superblock unpack/pack/dequantize.

Built strictly on public MIT llama.cpp GGML block layouts (``ggml-common.h`` /
``ggml-quants.c``) and PyPI ``gguf`` reference grids, covering all 22 public GGML
quantized tensor types including the 16 ``exact_wire`` formats, ``Q8_0``, ``Q2_0``,
and ``MXFP4``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

QK_K = 256
IQ1_DELTA = 0.125
KSIGNS_ENTRIES = 128

# Public llama.cpp kvalues_iq4nl and OCP MXFP4 E2M1 tables
KVALUES_IQ4NL: tuple[int, ...] = (
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
)
KVALUES_MXFP4: tuple[int, ...] = (
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
)

_LATTICE_LABELS = frozenset({"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"})
_GRID_CACHE: dict[str, Tensor] = {}
_KSIGNS: Tensor | None = None
_KSIGNS_INDEX: Tensor | None = None
_IQ1_GRID: Tensor | None = None


def _normalize_device(device: Any) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _cached_tensor_lut(key_name: str, make_cpu: Any, device: Any) -> Tensor:
    dev = _normalize_device(device)
    key = (key_name, dev)
    lut = _DEVICE_LUT_CACHE.get(key)
    if lut is None:
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"LUT {key_name!r} was not prewarmed on {dev} before CUDA graph capture"
            )
        src = make_cpu()
        lut = src.to(dev) if src.device != dev else src
        _DEVICE_LUT_CACHE[key] = lut
    return lut


def _to_dev(t: Tensor, device: Any) -> Tensor:
    return t.to(device) if device is not None and t.device != device else t


def _load_gguf_grid(label: str) -> Tensor:
    from gguf import quants

    cls = getattr(quants, label)
    cls.init_grid()
    n, v = cls.grid_shape
    return torch.tensor(np.array(cls.grid, dtype=np.float32).reshape(int(n), int(v)))


def lattice_grid(label: str, device: Any = None) -> Tensor:
    """Return llama.cpp lattice grid ``(entries, vec_dim)`` float32 for ``IQ2_*`` / ``IQ3_*``."""
    if label not in _LATTICE_LABELS:
        raise KeyError(f"unknown lattice label {label!r}; expected one of {sorted(_LATTICE_LABELS)}")
    if label not in _GRID_CACHE:
        _GRID_CACHE[label] = _load_gguf_grid(label)
    if device is None:
        return _GRID_CACHE[label]
    return _cached_tensor_lut(f"lattice_grid:{label}", lambda: _GRID_CACHE[label], device)


def ksigns(device: Any = None) -> Tensor:
    """Return the shared 128-entry even-parity sign-mask table ``(128,)`` uint8."""
    global _KSIGNS
    if _KSIGNS is None:
        from gguf import quants

        _KSIGNS = torch.from_numpy(np.frombuffer(quants.IQ2_XXS.ksigns, dtype=np.uint8).copy())
    if device is None:
        return _KSIGNS
    return _cached_tensor_lut("ksigns", lambda: _KSIGNS, device)


def _cached_u8_shifts(device: Any) -> Tensor:
    return _cached_tensor_lut(
        "u8_shifts", lambda: torch.arange(8, dtype=torch.uint8), device
    )


def ksigns_index(device: Any = None) -> Tensor:
    """Inverse of ``ksigns``: ``(256,)`` int64 mapping 8-bit mask -> 7-bit index (or -1)."""
    global _KSIGNS_INDEX
    if _KSIGNS_INDEX is None:
        tbl = ksigns()
        idx = torch.full((256,), -1, dtype=torch.int64)
        idx[tbl.to(torch.int64)] = torch.arange(KSIGNS_ENTRIES, dtype=torch.int64)
        _KSIGNS_INDEX = idx
    return _to_dev(_KSIGNS_INDEX, device)


def iq1_grid(device: Any = None) -> Tensor:
    """Return the shared ternary IQ1 grid ``(2048, 8)`` float32 in ``{-1, 0, 1}``."""
    global _IQ1_GRID
    if _IQ1_GRID is None:
        _IQ1_GRID = _load_gguf_grid("IQ1_S")
    return _to_dev(_IQ1_GRID, device)


def _fp16_from_u8_pair(b: Tensor) -> Tensor:
    """Decode ``(..., 2)`` uint8 little-endian bytes to float32 via fp16."""
    c = b.contiguous()
    if c.data_ptr() % 2 != 0:
        c = c.clone()
    return c.view(torch.float16).squeeze(-1).float()


def _u8_pair_from_f32(x: Tensor) -> Tensor:
    """Encode float32 ``(...)`` to little-endian fp16 ``(..., 2)`` uint8 bytes."""
    return x.to(torch.float16).contiguous().view(torch.uint8).reshape(*x.shape, 2)


def _u16_le(b: Tensor) -> Tensor:
    """Decode little-endian ``(..., 2)`` uint8 bytes into int32 ``0..65535``."""
    return b[..., 0].to(torch.int32) | (b[..., 1].to(torch.int32) << 8)


def _u32_le(b: Tensor) -> Tensor:
    """Decode little-endian ``(..., 4)`` uint8 bytes into int64 ``0..2^32-1``."""
    return (
        b[..., 0].to(torch.int64)
        | (b[..., 1].to(torch.int64) << 8)
        | (b[..., 2].to(torch.int64) << 16)
        | (b[..., 3].to(torch.int64) << 24)
    )


def _to_u16_le(v: Tensor) -> Tensor:
    """Encode int32/int64 ``(...)`` into little-endian ``(..., 2)`` uint8 bytes."""
    return torch.stack([v & 0xFF, (v >> 8) & 0xFF], dim=-1).to(torch.uint8)


def _to_u32_le(v: Tensor) -> Tensor:
    """Encode int64 ``(...)`` into little-endian ``(..., 4)`` uint8 bytes."""
    return torch.stack(
        [v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF],
        dim=-1,
    ).to(torch.uint8)


# ---------------------------------------------------------------------------
# Basic format descriptor (reader & type table)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GgufFormatSpec:
    name: str
    ggml_type: int
    block_size: int
    block_bytes: int
    bits: int | None = None
    group_size: int | None = None
    symmetric: bool | None = None

    @property
    def label(self) -> str:
        return self.name

    @property
    def bpw(self) -> float:
        return 8.0 * self.block_bytes / self.block_size

    @property
    def divisor(self) -> int:
        return self.block_size

    def storage_bytes(self, shape: tuple[int, int]) -> int:
        n, k = shape
        if k % self.block_size != 0:
            raise ValueError(f"{self.name}: k={k} is not divisible by block_size={self.block_size}")
        return int(n) * (int(k) // int(self.block_size)) * int(self.block_bytes)


# ---------------------------------------------------------------------------
# K-Quants: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (public llama.cpp block_q{2,3,4,5,6}_K)
# ---------------------------------------------------------------------------


@dataclass
class KQuantState:
    codes: Tensor
    scale: Tensor
    group_scale: Tensor
    min_scale: Tensor | None = None
    group_min: Tensor | None = None
    shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class KQuantFormat(GgufFormatSpec):
    @property
    def asymmetric(self) -> bool:
        return not self.symmetric

    @property
    def groups_per_block(self) -> int:
        return QK_K // int(self.group_size)

    def unpack(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> KQuantState:
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        nb = (n * k) // QK_K
        b = raw.reshape(nb, self.block_bytes)

        if self.name == "Q2_K":
            sc_raw = b[:, :16].to(torch.int32)
            group_scale = (sc_raw & 0x0F).float()
            group_min = (sc_raw >> 4).float()
            qs = b[:, 16:80].reshape(nb, 2, 32)
            # Two 128-weight halves; each 32-byte slice emits 4 shifts x (16 lo + 16 hi).
            codes_lo = torch.stack([(qs[:, :, 0:16] >> (2 * s)) & 0x03 for s in range(4)], dim=2)
            codes_hi = torch.stack([(qs[:, :, 16:32] >> (2 * s)) & 0x03 for s in range(4)], dim=2)
            codes = torch.stack([codes_lo, codes_hi], dim=3).reshape(nb, QK_K).to(torch.int8)
            d = _fp16_from_u8_pair(b[:, 80:82])
            dmin = _fp16_from_u8_pair(b[:, 82:84])
            return KQuantState(
                codes=codes, scale=d, group_scale=group_scale,
                min_scale=dmin, group_min=group_min, shape=shape,
            )

        if self.name == "Q3_K":
            hmask = b[:, :32]
            qs = b[:, 32:96].reshape(nb, 2, 32)
            sc_bytes = b[:, 96:108].to(torch.int32)
            low4 = torch.cat(
                [
                    sc_bytes[:, 0:4] & 0x0F,
                    sc_bytes[:, 4:8] & 0x0F,
                    sc_bytes[:, 0:4] >> 4,
                    sc_bytes[:, 4:8] >> 4,
                ],
                dim=1,
            )
            hi2 = torch.cat(
                [
                    (sc_bytes[:, 8:12] >> 0) & 0x03,
                    (sc_bytes[:, 8:12] >> 2) & 0x03,
                    (sc_bytes[:, 8:12] >> 4) & 0x03,
                    (sc_bytes[:, 8:12] >> 6) & 0x03,
                ],
                dim=1,
            )
            group_scale = ((low4 | (hi2 << 4)) - 32).float()
            d = _fp16_from_u8_pair(b[:, 108:110])
            q_lo = torch.stack([(qs >> (2 * s)) & 0x03 for s in range(4)], dim=2).reshape(nb, QK_K)
            q_hi = torch.stack([(hmask >> m) & 1 for m in range(8)], dim=1).reshape(nb, QK_K)
            codes = ((q_lo.to(torch.int16) | (q_hi.to(torch.int16) << 2)) - 4).to(torch.int8)
            return KQuantState(codes=codes, scale=d, group_scale=group_scale, shape=shape)

        if self.name == "Q4_K":
            d = _fp16_from_u8_pair(b[:, 0:2])
            dmin = _fp16_from_u8_pair(b[:, 2:4])
            sc = b[:, 4:16].to(torch.int32)
            group_scale = torch.cat(
                [
                    sc[:, 0:4] & 0x3F,
                    (sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4),
                ],
                dim=1,
            ).float()
            group_min = torch.cat(
                [
                    sc[:, 4:8] & 0x3F,
                    (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4),
                ],
                dim=1,
            ).float()
            qs = b[:, 16:144].reshape(nb, 4, 32)
            codes = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(nb, QK_K).to(torch.int8)
            return KQuantState(
                codes=codes, scale=d, group_scale=group_scale,
                min_scale=dmin, group_min=group_min, shape=shape,
            )

        if self.name == "Q5_K":
            d = _fp16_from_u8_pair(b[:, 0:2])
            dmin = _fp16_from_u8_pair(b[:, 2:4])
            sc = b[:, 4:16].to(torch.int32)
            group_scale = torch.cat(
                [
                    sc[:, 0:4] & 0x3F,
                    (sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4),
                ],
                dim=1,
            ).float()
            group_min = torch.cat(
                [
                    sc[:, 4:8] & 0x3F,
                    (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4),
                ],
                dim=1,
            ).float()
            qh = b[:, 16:48]
            qs = b[:, 48:176].reshape(nb, 4, 32)
            q_lo = torch.stack([qs & 0x0F, qs >> 4], dim=2).reshape(nb, QK_K)
            q_hi = torch.stack([(qh >> m) & 1 for m in range(8)], dim=1).reshape(nb, QK_K)
            codes = (q_lo | (q_hi << 4)).to(torch.int8)
            return KQuantState(
                codes=codes, scale=d, group_scale=group_scale,
                min_scale=dmin, group_min=group_min, shape=shape,
            )

        if self.name == "Q6_K":
            ql = b[:, :128].reshape(nb, 2, 64)
            qh = b[:, 128:192].reshape(nb, 2, 32)
            group_scale = b[:, 192:208].view(torch.int8).float()
            d = _fp16_from_u8_pair(b[:, 208:210])
            q0 = (ql[:, :, 0:32] & 0x0F) | (((qh >> 0) & 0x03) << 4)
            q1 = (ql[:, :, 32:64] & 0x0F) | (((qh >> 2) & 0x03) << 4)
            q2 = (ql[:, :, 0:32] >> 4) | (((qh >> 4) & 0x03) << 4)
            q3 = (ql[:, :, 32:64] >> 4) | (((qh >> 6) & 0x03) << 4)
            codes = (torch.stack([q0, q1, q2, q3], dim=2).reshape(nb, QK_K).to(torch.int16) - 32).to(torch.int8)
            return KQuantState(codes=codes, scale=d, group_scale=group_scale, shape=shape)

        raise NotImplementedError(self.name)

    def pack(self, state: KQuantState) -> dict[str, Tensor]:
        nb = int(state.scale.numel())
        dev = state.codes.device
        out = torch.zeros((nb, self.block_bytes), dtype=torch.uint8, device=dev)
        gs = state.group_scale.round().to(torch.int32).reshape(nb, -1)

        if self.name == "Q2_K":
            gm = state.group_min.round().to(torch.int32).reshape(nb, 16)
            out[:, :16] = ((gs & 0x0F) | ((gm & 0x0F) << 4)).to(torch.uint8)
            c = state.codes.to(torch.int32).reshape(nb, 2, 4, 2, 16) & 0x03
            lo = c[:, :, 0, 0] | (c[:, :, 1, 0] << 2) | (c[:, :, 2, 0] << 4) | (c[:, :, 3, 0] << 6)
            hi = c[:, :, 0, 1] | (c[:, :, 1, 1] << 2) | (c[:, :, 2, 1] << 4) | (c[:, :, 3, 1] << 6)
            out[:, 16:80] = torch.cat([lo, hi], dim=2).reshape(nb, 64).to(torch.uint8)
            out[:, 80:82] = _u8_pair_from_f32(state.scale.reshape(nb))
            out[:, 82:84] = _u8_pair_from_f32(state.min_scale.reshape(nb))
        elif self.name == "Q3_K":
            u = (state.codes.to(torch.int32) + 4).reshape(nb, 8, 32)
            hmask = torch.zeros((nb, 32), dtype=torch.int32, device=dev)
            for m in range(8):
                hmask |= ((u[:, m] >> 2) & 1) << m
            out[:, :32] = hmask.to(torch.uint8)
            u2 = u.reshape(nb, 2, 4, 32) & 0x03
            qs = u2[:, :, 0] | (u2[:, :, 1] << 2) | (u2[:, :, 2] << 4) | (u2[:, :, 3] << 6)
            out[:, 32:96] = qs.reshape(nb, 64).to(torch.uint8)
            s = (gs + 32) & 0x3F
            out[:, 96:100] = ((s[:, 0:4] & 0x0F) | ((s[:, 8:12] & 0x0F) << 4)).to(torch.uint8)
            out[:, 100:104] = ((s[:, 4:8] & 0x0F) | ((s[:, 12:16] & 0x0F) << 4)).to(torch.uint8)
            out[:, 104:108] = (
                ((s[:, 0:4] >> 4) & 0x03)
                | (((s[:, 4:8] >> 4) & 0x03) << 2)
                | (((s[:, 8:12] >> 4) & 0x03) << 4)
                | (((s[:, 12:16] >> 4) & 0x03) << 6)
            ).to(torch.uint8)
            out[:, 108:110] = _u8_pair_from_f32(state.scale.reshape(nb))
        elif self.name in ("Q4_K", "Q5_K"):
            gm = state.group_min.round().to(torch.int32).reshape(nb, 8)
            out[:, 0:2] = _u8_pair_from_f32(state.scale.reshape(nb))
            out[:, 2:4] = _u8_pair_from_f32(state.min_scale.reshape(nb))
            out[:, 4:8] = ((gs[:, 0:4] & 0x3F) | (((gs[:, 4:8] >> 4) & 0x03) << 6)).to(torch.uint8)
            out[:, 8:12] = ((gm[:, 0:4] & 0x3F) | (((gm[:, 4:8] >> 4) & 0x03) << 6)).to(torch.uint8)
            out[:, 12:16] = ((gs[:, 4:8] & 0x0F) | ((gm[:, 4:8] & 0x0F) << 4)).to(torch.uint8)
            c = state.codes.to(torch.int32).reshape(nb, 4, 2, 32)
            qs = (c[:, :, 0] & 0x0F) | ((c[:, :, 1] & 0x0F) << 4)
            if self.name == "Q4_K":
                out[:, 16:144] = qs.reshape(nb, 128).to(torch.uint8)
            else:
                c8 = c.reshape(nb, 8, 32)
                qh = torch.zeros((nb, 32), dtype=torch.int32, device=dev)
                for m in range(8):
                    qh |= ((c8[:, m] >> 4) & 1) << m
                out[:, 16:48] = qh.to(torch.uint8)
                out[:, 48:176] = qs.reshape(nb, 128).to(torch.uint8)
        elif self.name == "Q6_K":
            u = (state.codes.to(torch.int32) + 32).reshape(nb, 2, 4, 32)
            ql0 = (u[:, :, 0] & 0x0F) | ((u[:, :, 2] & 0x0F) << 4)
            ql1 = (u[:, :, 1] & 0x0F) | ((u[:, :, 3] & 0x0F) << 4)
            out[:, :128] = torch.cat([ql0, ql1], dim=2).reshape(nb, 128).to(torch.uint8)
            qh = (
                ((u[:, :, 0] >> 4) & 0x03)
                | (((u[:, :, 1] >> 4) & 0x03) << 2)
                | (((u[:, :, 2] >> 4) & 0x03) << 4)
                | (((u[:, :, 3] >> 4) & 0x03) << 6)
            )
            out[:, 128:192] = qh.reshape(nb, 64).to(torch.uint8)
            out[:, 192:208] = gs.to(torch.int8).view(torch.uint8)
            out[:, 208:210] = _u8_pair_from_f32(state.scale.reshape(nb))
        else:
            raise NotImplementedError(self.name)
        return {"blocks": out}

    def dequantize(self, state_or_packed: KQuantState | dict[str, Tensor], shape: tuple[int, int] | None = None) -> Tensor:
        st = self.unpack(state_or_packed, shape=shape) if isinstance(state_or_packed, dict) else state_or_packed
        out_shape = shape if shape is not None else st.shape
        nb = st.scale.numel()
        g = int(self.group_size)
        ng = QK_K // g
        codes = st.codes.float().reshape(nb, ng, g)
        s = (st.scale.reshape(nb, 1) * st.group_scale.reshape(nb, ng)).unsqueeze(-1)
        w = s * codes
        if not self.symmetric:
            m = (st.min_scale.reshape(nb, 1) * st.group_min.reshape(nb, ng)).unsqueeze(-1)
            w = w - m
        return w.reshape(out_shape)


# ---------------------------------------------------------------------------
# Lattices: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
# ---------------------------------------------------------------------------


@dataclass
class LatticeState:
    codes: Tensor
    sign: Tensor
    scale: Tensor
    group_scale: Tensor
    shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class LatticeFormat(GgufFormatSpec):
    vec_dim: int = 8
    scale_group: int = 32
    grid_entries: int = 256
    grid_index_bits: int = 8
    explicit_signs: bool = False
    scale_base: float = 0.5
    scale_step: float = 1.0
    scale_mul: float = 0.25
    scale_max: float = 15.5

    @property
    def groups_per_block(self) -> int:
        return QK_K // self.scale_group

    @property
    def chunks_per_group(self) -> int:
        return self.scale_group // 8

    @property
    def grids_per_chunk(self) -> int:
        return 8 // self.vec_dim

    @property
    def sign_scheme(self) -> str:
        return "explicit" if self.explicit_signs else "ksigns_parity"

    def grid(self, device: Any = None) -> Tensor:
        return lattice_grid(self.name, device=device)

    def unpack(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> LatticeState:
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        nb = (n * k) // QK_K
        b = raw.reshape(nb, self.block_bytes)
        d = _fp16_from_u8_pair(b[:, 0:2])

        if self.name == "IQ2_XXS":
            # 8 groups x 8 bytes: [4 bytes grid_idx, 4 bytes uint32(4x7b ksigns + 4b scale)]
            g8 = b[:, 2:66].reshape(nb, 8, 8)
            codes = g8[:, :, :4].reshape(nb, 32).to(torch.int16)
            aux1 = _u32_le(g8[:, :, 4:8])
            signs = torch.stack([(aux1 >> (7 * i)) & 0x7F for i in range(4)], dim=2).reshape(nb, 32).to(torch.uint8)
            gs = ((aux1 >> 28) & 0x0F).float()
            return LatticeState(codes=codes, sign=signs, scale=d, group_scale=gs, shape=shape)

        if self.name == "IQ2_XS":
            # 32 x uint16: [9b grid_idx, 7b ksigns] + 8 bytes scales (16 x 4b)
            qs16 = _u16_le(b[:, 2:66].reshape(nb, 32, 2))
            codes = (qs16 & 0x1FF).to(torch.int16)
            signs = ((qs16 >> 9) & 0x7F).to(torch.uint8)
            sc = b[:, 66:74].to(torch.int32)
            gs = torch.stack([sc & 0x0F, sc >> 4], dim=2).reshape(nb, 16).float()
            return LatticeState(codes=codes, sign=signs, scale=d, group_scale=gs, shape=shape)

        if self.name == "IQ2_S":
            # 32B low8 grid + 32B raw signs + 8B qh (4x2b per byte) + 8B scales (16x4b)
            qs_lo = b[:, 2:34].to(torch.int32)
            signs = b[:, 34:66].clone()
            qh = b[:, 66:74].to(torch.int32)
            hi = torch.stack([(qh >> (2 * i)) & 0x03 for i in range(4)], dim=2).reshape(nb, 32)
            codes = (qs_lo | (hi << 8)).to(torch.int16)
            sc = b[:, 74:82].to(torch.int32)
            gs = torch.stack([sc & 0x0F, sc >> 4], dim=2).reshape(nb, 16).float()
            return LatticeState(codes=codes, sign=signs, scale=d, group_scale=gs, shape=shape)

        if self.name == "IQ3_XXS":
            # 64B grid_idx (8b each) + 8 x uint32 (4x7b ksigns + 4b scale)
            codes = b[:, 2:66].to(torch.int16)
            aux = _u32_le(b[:, 66:98].reshape(nb, 8, 4))
            signs = torch.stack([(aux >> (7 * i)) & 0x7F for i in range(4)], dim=2).reshape(nb, 32).to(torch.uint8)
            gs = ((aux >> 28) & 0x0F).float()
            return LatticeState(codes=codes, sign=signs, scale=d, group_scale=gs, shape=shape)

        if self.name == "IQ3_S":
            qs = b[:, 2:66].to(torch.int32)
            qh = b[:, 66:74].to(torch.int32)
            signs = b[:, 74:106].clone()
            scales = b[:, 106:110].to(torch.int32)
            hi = torch.stack([(qh >> m) & 1 for m in range(8)], dim=2).reshape(nb, 64)
            codes = (qs | (hi << 8)).to(torch.int16)
            gs = torch.stack([scales & 0x0F, scales >> 4], dim=2).reshape(nb, 8).float()
            return LatticeState(codes=codes, sign=signs, scale=d, group_scale=gs, shape=shape)

        raise NotImplementedError(self.name)

    def pack(self, state: LatticeState) -> dict[str, Tensor]:
        nb = int(state.scale.numel())
        dev = state.codes.device
        out = torch.zeros((nb, self.block_bytes), dtype=torch.uint8, device=dev)
        out[:, 0:2] = _u8_pair_from_f32(state.scale.reshape(nb))

        if self.name == "IQ2_XXS":
            c = (state.codes.to(torch.int32) & 0xFF).reshape(nb, 8, 4).to(torch.uint8)
            s = (state.sign.to(torch.int64) & 0x7F).reshape(nb, 8, 4)
            gs = (state.group_scale.round().to(torch.int64) & 0x0F).reshape(nb, 8)
            aux1 = s[:, :, 0] | (s[:, :, 1] << 7) | (s[:, :, 2] << 14) | (s[:, :, 3] << 21) | (gs << 28)
            g8 = torch.cat([c, _to_u32_le(aux1)], dim=2)
            out[:, 2:66] = g8.reshape(nb, 64)
            return {"blocks": out}

        if self.name == "IQ2_XS":
            c = (state.codes.to(torch.int32) & 0x1FF).reshape(nb, 32)
            s = (state.sign.to(torch.int32) & 0x7F).reshape(nb, 32)
            out[:, 2:66] = _to_u16_le(c | (s << 9)).reshape(nb, 64)
            gs = (state.group_scale.round().to(torch.int32) & 0x0F).reshape(nb, 8, 2)
            out[:, 66:74] = (gs[:, :, 0] | (gs[:, :, 1] << 4)).to(torch.uint8)
            return {"blocks": out}

        if self.name == "IQ2_S":
            c = state.codes.to(torch.int32).reshape(nb, 32)
            out[:, 2:34] = (c & 0xFF).to(torch.uint8)
            out[:, 34:66] = state.sign.to(torch.uint8).reshape(nb, 32)
            hi = ((c >> 8) & 0x03).reshape(nb, 8, 4)
            out[:, 66:74] = (hi[:, :, 0] | (hi[:, :, 1] << 2) | (hi[:, :, 2] << 4) | (hi[:, :, 3] << 6)).to(torch.uint8)
            gs = (state.group_scale.round().to(torch.int32) & 0x0F).reshape(nb, 8, 2)
            out[:, 74:82] = (gs[:, :, 0] | (gs[:, :, 1] << 4)).to(torch.uint8)
            return {"blocks": out}

        if self.name == "IQ3_XXS":
            out[:, 2:66] = (state.codes.to(torch.int32) & 0xFF).reshape(nb, 64).to(torch.uint8)
            s = (state.sign.to(torch.int64) & 0x7F).reshape(nb, 8, 4)
            gs = (state.group_scale.round().to(torch.int64) & 0x0F).reshape(nb, 8)
            aux = s[:, :, 0] | (s[:, :, 1] << 7) | (s[:, :, 2] << 14) | (s[:, :, 3] << 21) | (gs << 28)
            out[:, 66:98] = _to_u32_le(aux).reshape(nb, 32)
            return {"blocks": out}

        if self.name == "IQ3_S":
            c = state.codes.to(torch.int32).reshape(nb, 64)
            out[:, 2:66] = (c & 0xFF).to(torch.uint8)
            hi = ((c >> 8) & 1).reshape(nb, 8, 8)
            qh = torch.zeros((nb, 8), dtype=torch.int32, device=dev)
            for m in range(8):
                qh |= hi[:, :, m] << m
            out[:, 66:74] = qh.to(torch.uint8)
            out[:, 74:106] = state.sign.to(torch.uint8).reshape(nb, 32)
            gs = state.group_scale.round().to(torch.int32).reshape(nb, 4, 2)
            out[:, 106:110] = ((gs[:, :, 0] & 0x0F) | ((gs[:, :, 1] & 0x0F) << 4)).to(torch.uint8)
            return {"blocks": out}

        raise NotImplementedError(self.name)

    def dequantize(self, state_or_packed: LatticeState | dict[str, Tensor], shape: tuple[int, int] | None = None) -> Tensor:
        st = self.unpack(state_or_packed, shape) if isinstance(state_or_packed, dict) else state_or_packed
        out_shape = shape if shape is not None else st.shape
        dev = st.codes.device
        nb = int(st.scale.numel())
        grid_lut = lattice_grid(self.name, device=dev)
        vals = grid_lut[st.codes.to(torch.int64)].reshape(
            nb, self.groups_per_block, self.chunks_per_group, 8
        )
        sign_bytes = st.sign if self.explicit_signs else ksigns(device=dev)[st.sign.to(torch.int64)]
        bits = (sign_bytes.unsqueeze(-1) >> _cached_u8_shifts(dev)) & 1
        signs = (1.0 - 2.0 * bits.to(torch.float32)).reshape(
            nb, self.groups_per_block, self.chunks_per_group, 8
        )
        db = st.scale.reshape(nb, 1) * (self.scale_base + self.scale_step * st.group_scale)
        if self.scale_mul != 1.0:
            db = db * self.scale_mul
        return (db.reshape(nb, self.groups_per_block, 1, 1) * vals * signs).reshape(out_shape)


# ---------------------------------------------------------------------------
# IQ1: IQ1_S and IQ1_M
# ---------------------------------------------------------------------------


@dataclass
class Iq1State:
    codes: Tensor
    delta: Tensor
    scale: Tensor
    group_scale: Tensor
    shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class Iq1Format(GgufFormatSpec):
    scale_group: int = 32
    delta_per_grid: bool = False
    scale_max: float = 15.0

    @property
    def groups_per_block(self) -> int:
        return QK_K // self.scale_group

    @property
    def grids_per_group(self) -> int:
        return self.scale_group // 8

    def grid(self, device: Any = None) -> Tensor:
        return iq1_grid(device=device)

    def unpack(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> Iq1State:
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        nb = (n * k) // QK_K
        b = raw.reshape(nb, self.block_bytes)

        if self.name == "IQ1_S":
            d = _fp16_from_u8_pair(b[:, 0:2])
            qs = b[:, 2:34].to(torch.int32)
            qh16 = _u16_le(b[:, 34:50].reshape(nb, 8, 2))
            hi = torch.stack([(qh16 >> (3 * i)) & 0x07 for i in range(4)], dim=2).reshape(nb, 32)
            codes = (qs | (hi << 8)).to(torch.int16)
            gs = ((qh16 >> 12) & 0x07).float()
            delta = ((qh16 >> 15) & 1).to(torch.uint8)
            return Iq1State(codes=codes, delta=delta, scale=d, group_scale=gs, shape=shape)

        if self.name == "IQ1_M":
            qs = b[:, 0:32].to(torch.int32)
            qh = b[:, 32:48].to(torch.int32)
            nib = torch.stack([qh & 0x0F, qh >> 4], dim=2).reshape(nb, 32)
            codes = (qs | ((nib & 0x07) << 8)).to(torch.int16)
            delta = ((nib >> 3) & 1).to(torch.uint8)
            sc16 = _u16_le(b[:, 48:56].reshape(nb, 4, 2))
            gs = torch.stack([(sc16 >> (3 * i)) & 0x07 for i in range(4)], dim=2).reshape(nb, 16).float()
            d_bits = (
                ((sc16[:, 0] >> 12) & 0x0F)
                | (((sc16[:, 1] >> 12) & 0x0F) << 4)
                | (((sc16[:, 2] >> 12) & 0x0F) << 8)
                | (((sc16[:, 3] >> 12) & 0x0F) << 12)
            )
            d = _fp16_from_u8_pair(_to_u16_le(d_bits))
            return Iq1State(codes=codes, delta=delta, scale=d, group_scale=gs, shape=shape)

        raise NotImplementedError(self.name)

    def pack(self, state: Iq1State) -> dict[str, Tensor]:
        nb = int(state.scale.numel())
        dev = state.codes.device
        out = torch.zeros((nb, self.block_bytes), dtype=torch.uint8, device=dev)

        if self.name == "IQ1_S":
            out[:, 0:2] = _u8_pair_from_f32(state.scale.reshape(nb))
            c = state.codes.to(torch.int32).reshape(nb, 32)
            out[:, 2:34] = (c & 0xFF).to(torch.uint8)
            hi = ((c >> 8) & 0x07).reshape(nb, 8, 4)
            gs = (state.group_scale.round().to(torch.int32) & 0x07).reshape(nb, 8)
            dl = (state.delta.to(torch.int32) & 1).reshape(nb, 8)
            qh16 = (
                hi[:, :, 0]
                | (hi[:, :, 1] << 3)
                | (hi[:, :, 2] << 6)
                | (hi[:, :, 3] << 9)
                | (gs << 12)
                | (dl << 15)
            )
            out[:, 34:50] = _to_u16_le(qh16).reshape(nb, 16)
            return {"blocks": out}

        if self.name == "IQ1_M":
            c = state.codes.to(torch.int32).reshape(nb, 32)
            out[:, 0:32] = (c & 0xFF).to(torch.uint8)
            hi = (c >> 8) & 0x07
            dl = state.delta.to(torch.int32).reshape(nb, 32) & 1
            nib = (hi | (dl << 3)).reshape(nb, 16, 2)
            out[:, 32:48] = (nib[:, :, 0] | (nib[:, :, 1] << 4)).to(torch.uint8)
            gs = (state.group_scale.round().to(torch.int32) & 0x07).reshape(nb, 4, 4)
            d_u16 = _u16_le(_u8_pair_from_f32(state.scale.reshape(nb)))
            d_nibs = torch.stack([(d_u16 >> (4 * i)) & 0x0F for i in range(4)], dim=1)
            sc16 = (
                gs[:, :, 0]
                | (gs[:, :, 1] << 3)
                | (gs[:, :, 2] << 6)
                | (gs[:, :, 3] << 9)
                | (d_nibs << 12)
            )
            out[:, 48:56] = _to_u16_le(sc16).reshape(nb, 8)
            return {"blocks": out}

        raise NotImplementedError(self.name)

    def dequantize(self, state_or_packed: Iq1State | dict[str, Tensor], shape: tuple[int, int] | None = None) -> Tensor:
        from gguf import quants

        if isinstance(state_or_packed, dict):
            raw_t = state_or_packed["blocks"]
            out_shape = shape
        else:
            raw_t = self.pack(state_or_packed)["blocks"]
            out_shape = shape if shape is not None else state_or_packed.shape
        raw = raw_t.detach().cpu().contiguous().view(torch.uint8).numpy()
        cls = getattr(quants, self.name)
        cls.init_grid()
        w = cls.dequantize_blocks(raw.reshape(-1, self.block_bytes))
        return torch.from_numpy(np.array(w, dtype=np.float32)).reshape(out_shape).to(raw_t.device)


# ---------------------------------------------------------------------------
# IQ4: IQ4_NL and IQ4_XS
# ---------------------------------------------------------------------------


@dataclass
class Iq4State:
    codes: Tensor
    scale: Tensor
    group_scale: Tensor | None = None
    shape: tuple[int, int] | None = None


_DEVICE_LUT_CACHE: dict[tuple[str, torch.device], Tensor] = {}


def _cached_device_lut(name: str, values: tuple[float, ...], device: torch.device) -> Tensor:
    dev = _normalize_device(device)
    key = (name, dev)
    lut = _DEVICE_LUT_CACHE.get(key)
    if lut is None:
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"LUT {name!r} was not prewarmed on {dev} before CUDA graph capture"
            )
        lut = torch.tensor(values, dtype=torch.float32, device=dev)
        _DEVICE_LUT_CACHE[key] = lut
    return lut


def prewarm_gguf_spec_luts(device: torch.device) -> None:
    """Pre-allocate device LUTs (IQ4, MXFP4, IQ2/IQ3 lattice grids, ksigns, and bit shifts) so CUDA graph capture never copies from host."""
    dev = _normalize_device(device)
    _cached_device_lut("iq4nl", KVALUES_IQ4NL, dev)
    _cached_device_lut("mxfp4", KVALUES_MXFP4, dev)
    ksigns(device=dev)
    _cached_u8_shifts(dev)
    for label in sorted(_LATTICE_LABELS):
        lattice_grid(label, device=dev)


@dataclass(frozen=True)
class Iq4Format(GgufFormatSpec):
    leveled: bool = False

    @property
    def groups_per_block(self) -> int:
        return self.block_size // int(self.group_size)

    def unpack(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> Iq4State:
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        if self.name == "IQ4_NL":
            nb = (n * k) // 32
            b = raw.reshape(nb, 18)
            d = _fp16_from_u8_pair(b[:, 0:2])
            qs = b[:, 2:18]
            codes = torch.cat([qs & 0x0F, qs >> 4], dim=1).to(torch.uint8)
            return Iq4State(codes=codes, scale=d, shape=shape)
        if self.name == "IQ4_XS":
            nb = (n * k) // 256
            b = raw.reshape(nb, 136)
            d = _fp16_from_u8_pair(b[:, 0:2])
            sh = _u16_le(b[:, 2:4])
            sl = b[:, 4:8].to(torch.int32)
            lo4 = torch.stack([sl & 0x0F, sl >> 4], dim=2).reshape(nb, 8)
            hi2 = torch.stack([(sh >> (2 * i)) & 0x03 for i in range(8)], dim=1)
            ls = ((lo4 | (hi2 << 4)) - 32).float()
            qs = b[:, 8:136].reshape(nb, 8, 16)
            codes = torch.cat([qs & 0x0F, qs >> 4], dim=2).reshape(nb, 256).to(torch.uint8)
            return Iq4State(codes=codes, scale=d, group_scale=ls, shape=shape)
        raise NotImplementedError(self.name)

    def dequantize(self, state_or_packed: Iq4State | dict[str, Tensor], shape: tuple[int, int] | None = None) -> Tensor:
        st = self.unpack(state_or_packed, shape) if isinstance(state_or_packed, dict) else state_or_packed
        out_shape = shape if shape is not None else st.shape
        lut = _cached_device_lut("iq4nl", KVALUES_IQ4NL, st.codes.device)
        vals = lut[st.codes.to(torch.int64)]
        if self.name == "IQ4_NL":
            return (vals * st.scale.unsqueeze(1)).reshape(out_shape)
        if self.name == "IQ4_XS":
            nb = int(st.scale.numel())
            vals = vals.reshape(nb, 8, 32)
            return (vals * (st.scale.unsqueeze(1) * st.group_scale).unsqueeze(2)).reshape(out_shape)
        raise NotImplementedError(self.name)


# ---------------------------------------------------------------------------
# Block-affine legacy types (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0) & Q2_0 (type 42)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockAffineFormat(GgufFormatSpec):
    has_min: bool = False

    def dequantize(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> Tensor:
        if self.name != "Q8_0":
            raise NotImplementedError(f"{self.name}: dequantize is not implemented")
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        nb = (n * k) // 32
        b = raw.reshape(nb, 34)
        d = _fp16_from_u8_pair(b[:, 0:2])
        q = b[:, 2:34].contiguous().view(torch.int8).float()
        return (q * d.unsqueeze(1)).reshape(shape)


@dataclass
class BlockQ1State:
    codes: Tensor
    scale: Tensor
    shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class BlockQ1Format(GgufFormatSpec):
    def unpack(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> BlockQ1State:
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        nb = (n * k) // 128
        b = raw.reshape(nb, 18)
        d = _fp16_from_u8_pair(b[:, 0:2])
        qs = b[:, 2:18]
        shifts = torch.arange(8, device=qs.device, dtype=torch.uint8)
        u = ((qs.unsqueeze(-1) >> shifts) & 1).reshape(nb, 128)
        return BlockQ1State(codes=u, scale=d, shape=shape)

    def dequantize(
        self, state_or_packed: BlockQ1State | dict[str, Tensor], shape: tuple[int, int] | None = None
    ) -> Tensor:
        st = self.unpack(state_or_packed, shape) if isinstance(state_or_packed, dict) else state_or_packed
        out_shape = shape if shape is not None else st.shape
        sign = st.codes.float().mul(2.0).sub(1.0)
        return (sign * st.scale.unsqueeze(1)).reshape(out_shape)


@dataclass
class BlockQ2State:
    codes: Tensor
    scale: Tensor
    shape: tuple[int, int] | None = None


@dataclass(frozen=True)
class BlockQ2Format(GgufFormatSpec):
    def unpack(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> BlockQ2State:
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        nb = (n * k) // 64
        b = raw.reshape(nb, 18)
        d = _fp16_from_u8_pair(b[:, 0:2])
        qs = b[:, 2:18]
        u = torch.stack([(qs >> s) & 0x03 for s in (0, 2, 4, 6)], dim=-1).reshape(nb, 64).to(torch.uint8)
        return BlockQ2State(codes=u, scale=d, shape=shape)

    def dequantize(self, state_or_packed: BlockQ2State | dict[str, Tensor], shape: tuple[int, int] | None = None) -> Tensor:
        st = self.unpack(state_or_packed, shape) if isinstance(state_or_packed, dict) else state_or_packed
        out_shape = shape if shape is not None else st.shape
        return ((st.codes.float() - 1.0) * st.scale.unsqueeze(1)).reshape(out_shape)


# ---------------------------------------------------------------------------
# MXFP4 (OCP E2M1 + E8M0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mxfp4Format(GgufFormatSpec):
    def storage_bytes(self, shape: tuple[int, int]) -> int:
        n, k = shape
        if k % self.block_size != 0:
            raise ValueError(f"{self.name}: k={k} is not divisible by block_size={self.block_size}")
        return int(n) * (int(k) // int(self.block_size)) * int(self.block_bytes)

    def dequantize(self, packed: dict[str, Tensor], shape: tuple[int, int]) -> Tensor:
        raw = packed["blocks"].contiguous().view(torch.uint8)
        n, k = shape
        nb = (n * k) // 32
        b = raw.reshape(nb, 17)
        e = b[:, 0].to(torch.int32)
        # KVALUES_MXFP4 is 2 * E2M1, so scale is 2^(e - 128) = 0.5 * 2^(e - 127).
        scale = torch.where(
            e == 255,
            torch.full((nb,), float("nan"), device=raw.device),
            torch.pow(2.0, (e - 128).float()),
        )
        qs = b[:, 1:17].to(torch.int64)
        lut = _cached_device_lut("mxfp4", KVALUES_MXFP4, raw.device)
        vals = torch.cat([lut[qs & 0x0F], lut[qs >> 4]], dim=1)
        return (vals * scale.unsqueeze(1)).reshape(shape)


# Public registries mirroring the exact names used by exact_wire / gguf_pack / kquant_unpack
KQUANTS: dict[str, KQuantFormat] = {
    "Q2_K": KQuantFormat("Q2_K", 10, 256, 84, bits=2, group_size=16, symmetric=False),
    "Q3_K": KQuantFormat("Q3_K", 11, 256, 110, bits=3, group_size=16, symmetric=True),
    "Q4_K": KQuantFormat("Q4_K", 12, 256, 144, bits=4, group_size=32, symmetric=False),
    "Q5_K": KQuantFormat("Q5_K", 13, 256, 176, bits=5, group_size=32, symmetric=False),
    "Q6_K": KQuantFormat("Q6_K", 14, 256, 210, bits=6, group_size=16, symmetric=True),
}

LATTICES: dict[str, LatticeFormat] = {
    "IQ2_XXS": LatticeFormat("IQ2_XXS", 16, 256, 66, vec_dim=8, scale_group=32, grid_entries=256, grid_index_bits=8, explicit_signs=False, scale_base=0.5, scale_step=1.0, scale_mul=0.25, scale_max=15.5),
    "IQ2_XS": LatticeFormat("IQ2_XS", 17, 256, 74, vec_dim=8, scale_group=16, grid_entries=512, grid_index_bits=9, explicit_signs=False, scale_base=0.5, scale_step=1.0, scale_mul=0.25, scale_max=15.5),
    "IQ3_XXS": LatticeFormat("IQ3_XXS", 18, 256, 98, vec_dim=4, scale_group=32, grid_entries=256, grid_index_bits=8, explicit_signs=False, scale_base=0.5, scale_step=1.0, scale_mul=0.5, scale_max=15.5),
    "IQ3_S": LatticeFormat("IQ3_S", 21, 256, 110, vec_dim=4, scale_group=32, grid_entries=512, grid_index_bits=9, explicit_signs=True, scale_base=1.0, scale_step=2.0, scale_mul=1.0, scale_max=31.0),
    "IQ2_S": LatticeFormat("IQ2_S", 22, 256, 82, vec_dim=8, scale_group=16, grid_entries=1024, grid_index_bits=10, explicit_signs=True, scale_base=0.5, scale_step=1.0, scale_mul=0.25, scale_max=15.5),
}

IQ1S: dict[str, Iq1Format] = {
    "IQ1_S": Iq1Format("IQ1_S", 19, 256, 50, scale_group=32, delta_per_grid=False, scale_max=15.0),
    "IQ1_M": Iq1Format("IQ1_M", 29, 256, 56, scale_group=16, delta_per_grid=True, scale_max=15.0),
}

IQ4_NL = Iq4Format("IQ4_NL", 20, 32, 18, group_size=32, leveled=False)
IQ4_XS = Iq4Format("IQ4_XS", 23, 256, 136, group_size=32, leveled=True)
MXFP4 = Mxfp4Format("MXFP4", 39, 32, 17, group_size=32)

BLOCK_AFFINES: dict[str, BlockAffineFormat] = {
    "Q4_0": BlockAffineFormat("Q4_0", 2, 32, 18, bits=4, symmetric=True, has_min=False),
    "Q4_1": BlockAffineFormat("Q4_1", 3, 32, 20, bits=4, symmetric=False, has_min=True),
    "Q5_0": BlockAffineFormat("Q5_0", 6, 32, 22, bits=5, symmetric=True, has_min=False),
    "Q5_1": BlockAffineFormat("Q5_1", 7, 32, 24, bits=5, symmetric=False, has_min=True),
    "Q8_0": BlockAffineFormat("Q8_0", 8, 32, 34, bits=8, symmetric=True, has_min=False),
}
Q8_0 = BLOCK_AFFINES["Q8_0"]
Q4_K = KQUANTS["Q4_K"]
Q1_0 = BlockQ1Format("Q1_0", 41, 128, 18, bits=1, symmetric=True)
Q2_0 = BlockQ2Format("Q2_0", 42, 64, 18, bits=2, symmetric=True)

GGUF_FORMATS: dict[str, GgufFormatSpec] = {
    **BLOCK_AFFINES,
    "Q1_0": Q1_0,
    "Q2_0": Q2_0,
    **KQUANTS,
    **LATTICES,
    **IQ1S,
    "IQ4_NL": IQ4_NL,
    "IQ4_XS": IQ4_XS,
}

# Short type aliases matching schema annotations
KQuant = KQuantFormat
Lattice = LatticeFormat
Iq1 = Iq1Format
Iq4 = Iq4Format
