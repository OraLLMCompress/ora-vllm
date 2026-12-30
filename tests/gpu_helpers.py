"""Shared GPU test helpers (L2 parity, synthetic GGUF block generation, FWHT-128, and CPU EXL3 reference)."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import pytest

from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS
from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS, format_block_size


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    assert torch.isfinite(got).all(), "Non-finite output!"
    return float((got.float() - ref.float()).norm().item() / max(float(ref.float().norm().item()), 1e-8))


def _make_safe_gguf_blocks(fmt: str, n: int, k: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(raw_u8_cuda, dequant_fp32_cuda)`` with valid finite FP16 scales."""
    spec = EXACT_WIRE_SPECS[fmt]
    blk_elems = format_block_size(BLOCK_QUANT_FORMATS[fmt])
    nb = k // blk_elems
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randint(0, 256, (n, nb, spec.block_bytes), dtype=torch.uint8, generator=g)
    safe_s = torch.tensor([0x00, 0x28], dtype=torch.uint8)  # fp16 = 0.03125
    # Set FP16 scale byte pairs cleanly per format
    if fmt == "Q1_0":
        # Exercise distinguishable half-block scales: positive, negative, zero, and FP16 subnormal.
        palette = torch.tensor(
            [
                [0x00, 0x28],  # +0.03125
                [0x00, 0xAC],  # -0.0625
                [0x00, 0x00],  # +0.0
                [0x05, 0x00],  # FP16 subnormal (~3e-7)
                [0x33, 0x2A],  # +0.04999
                [0xCD, 0xA9],  # -0.04501
            ],
            dtype=torch.uint8,
        )
        idx = (torch.arange(n).unsqueeze(1) * 3 + torch.arange(nb).unsqueeze(0)) % palette.shape[0]
        raw[:, :, 0:2] = palette[idx]
    elif fmt == "MXFP4":
        raw[:, :, 0] = 124  # E8M0 = 2^-3
    elif fmt in ("Q2_K",):
        raw[:, :, 80:82] = safe_s
        raw[:, :, 82:84] = safe_s
    elif fmt == "Q3_K":
        raw[:, :, 108:110] = safe_s
    elif fmt == "Q6_K":
        raw[:, :, 208:210] = safe_s
    elif fmt in ("Q4_K", "Q5_K"):
        raw[:, :, 0:2] = safe_s
        raw[:, :, 2:4] = safe_s
    elif fmt == "IQ1_M":
        # IQ1_M splits the 16-bit FP16 scale d across the top 4 bits of scales bytes 48..55
        raw[:, :, 48:56] = (raw[:, :, 48:56] & 0x0F) | 0x20  # exponent bits finite (~0.008)
    else:
        raw[:, :, 0:2] = safe_s
    raw_2d = raw.reshape(n, nb * spec.block_bytes).cuda()
    ref_w = BLOCK_QUANT_FORMATS[fmt].dequantize({"blocks": raw_2d}, shape=(n, k)).float()
    return raw_2d, ref_w


def _fwht128_rows_f32(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal H_128 transform along the last dimension (size multiple of 128) in FP32."""
    orig_shape = x.shape
    y = x.float().reshape(-1, 128).clone()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 128)
        h *= 2
    y *= 1.0 / (128.0**0.5)
    return y.reshape(orig_shape)


def _exl3_linear_ref_cpu(
    x: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    k2: int,
    codebook: str,
) -> torch.Tensor:
    """Exact FP32 CPU reference for ``y = sv * H_N(hatW @ H_K(su * x))``."""
    from ora_vllm.kernels.formats.exl3 import decode_exl3_exact_wire_cpu

    xf = x.detach().cpu().float()
    if su is not None:
        xf = xf * su.detach().cpu().float()
    xh = _fwht128_rows_f32(xf)
    hatw = decode_exl3_exact_wire_cpu(wire, k2, codebook).float()
    yh = xh @ hatw.t()
    y = _fwht128_rows_f32(yh)
    if sv is not None:
        y = y * sv.detach().cpu().float()
    return y


@contextlib.contextmanager
def _record_exact_wire_launches(monkeypatch: pytest.MonkeyPatch):
    """Patch every MoE-route exact_wire ``build_kernel`` binding and yield the set of recorded specs."""
    from ora_vllm.kernels.exact_wire import common as ew_common
    from ora_vllm.kernels.exact_wire import exl3_kernels as ek
    from ora_vllm.kernels.exact_wire import kernels as kw_mod
    from ora_vllm.kernels.exact_wire.exl3_kernels import launch as ek_launch
    from ora_vllm.kernels.exact_wire.exl3_kernels import multirate as ek_mr
    from ora_vllm.kernels.exact_wire.kernels import gemm as kw_gemm
    from ora_vllm.kernels.exact_wire.kernels import routing as kw_route

    launched: set[tuple[type, tuple[tuple[str, object], ...]]] = set()
    orig_build = ew_common.build_kernel

    def _wrapped(spec):
        launched.add((spec[0], tuple(sorted(spec[1].items()))))
        return orig_build(spec)

    with monkeypatch.context() as mp:
        for mod_target in (ew_common, ek, ek_launch, ek_mr, kw_mod, kw_route, kw_gemm):
            mp.setattr(mod_target, "build_kernel", _wrapped)
        yield launched
