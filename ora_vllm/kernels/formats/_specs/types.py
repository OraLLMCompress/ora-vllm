"""Minimal standalone format/scheme descriptors for open-source humming."""

from __future__ import annotations

import dataclasses
import re


@dataclasses.dataclass(frozen=True)
class Format:
    name: str


@dataclasses.dataclass(frozen=True)
class IntAffine(Format):
    num_bits: int
    group_size: int
    symmetric: bool = False


@dataclasses.dataclass(frozen=True)
class Trellis(Format):
    rate: int | float
    codebook: str


@dataclasses.dataclass(frozen=True)
class ActFormat:
    name: str


@dataclasses.dataclass(frozen=True)
class Scheme:
    weight: Format
    act: ActFormat


A16 = ActFormat("A16")
A8_INT8 = ActFormat("INT8")
A8_FP8 = ActFormat("FP8")
A8_MXFP8 = ActFormat("MXFP8")
A4_NVFP4 = ActFormat("NVFP4")

ACT_FORMATS: dict[str, ActFormat] = {
    "a16": A16,
    "A16": A16,
    "bf16": A16,
    "fp16": A16,
    "int8": A8_INT8,
    "INT8": A8_INT8,
    "INT8:g0": ActFormat("INT8:g0"),
    "INT8:g32": ActFormat("INT8:g32"),
    "INT8:g128": ActFormat("INT8:g128"),
    "fp8": A8_FP8,
    "FP8": A8_FP8,
    "mxfp8": A8_MXFP8,
    "MXFP8": A8_MXFP8,
    "nvfp4": A4_NVFP4,
    "NVFP4": A4_NVFP4,
}

_INT_RE = re.compile(r"^INT(\d+):g(\d+)(:sym)?$")
_TRELLIS_RE = re.compile(r"^K(\d+(?:\.5)?):([a-z0-9_]+)$")


def parse_weight(label: str) -> Format:
    s = str(label).strip()
    m = _INT_RE.match(s)
    if m:
        return IntAffine(
            name=s,
            num_bits=int(m.group(1)),
            group_size=int(m.group(2)),
            symmetric=bool(m.group(3)),
        )
    m = _TRELLIS_RE.match(s)
    if m:
        raw_rate = m.group(1)
        rate: int | float = float(raw_rate) if "." in raw_rate else int(raw_rate)
        return Trellis(name=s, rate=rate, codebook=m.group(2))
    return Format(name=s)
