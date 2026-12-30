"""Synthetic well-conditioned GGUF and EXL3 wire generators for offline kernel timing."""

from __future__ import annotations

import torch

from ora_vllm.kernels.formats.exl3 import pack_exl3_exact_wire, resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import (
    EXACT_WIRE_SPECS,
    pack_exact_from_blocks,
)


def _synthetic_gguf_wire(
    fmt: str, wire_n: int, shape_k: int, device: torch.device, *, seed: int = 17
) -> tuple[torch.Tensor, torch.Tensor | None]:
    spec = EXACT_WIRE_SPECS[fmt.upper()]
    n_blocks = shape_k // spec.block_size
    # Deterministic non-zero synthetic superblocks with safe small FP16 scales
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randint(0, 256, (wire_n, n_blocks * spec.block_bytes), dtype=torch.uint8, generator=g)
    raw_b = raw.reshape(wire_n, n_blocks, spec.block_bytes)
    safe_s = torch.tensor([0x00, 0x28], dtype=torch.uint8)  # fp16 ~0.03125
    fu = fmt.upper()
    if fu == "MXFP4":
        raw_b[:, :, 0] = 124
    elif fu == "IQ1_M":
        raw_b[:, :, 48:56] = (raw_b[:, :, 48:56] & 0x0F) | 0x20
    elif fu == "Q2_K":
        raw_b[:, :, 80:82] = safe_s
        raw_b[:, :, 82:84] = safe_s
    elif fu == "Q3_K":
        raw_b[:, :, 108:110] = safe_s
    elif fu == "Q6_K":
        raw_b[:, :, 208:210] = safe_s
    else:
        for off in (0, 2, spec.block_bytes - 4, spec.block_bytes - 2):
            if 0 <= off <= spec.block_bytes - 2:
                raw_b[:, :, off : off + 2] = safe_s
    return pack_exact_from_blocks(raw_b.reshape(wire_n, -1).to(device), fmt, wire_n, shape_k)


def _synthetic_moe_gguf_wire(
    fmt: str, num_experts: int, shape_n: int, shape_k: int, device: torch.device, *, seed: int = 17
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # Pack enough distinct valid base experts so rolling (row_block, k_block) never repeats any
    # expert matrix even when num_experts > rb * kb, catching routing bugs while staying fast.
    w0, ds0 = _synthetic_gguf_wire(fmt, shape_n, shape_k, device, seed=seed)
    rb, kb = int(w0.shape[0]), int(w0.shape[1])
    period = max(1, rb * kb)
    n_bases = max(1, (num_experts + period - 1) // period)
    bases_w = [w0]
    bases_ds = [ds0]
    for b in range(1, n_bases):
        wb, dsb = _synthetic_gguf_wire(fmt, shape_n, shape_k, device, seed=seed + b * 97)
        bases_w.append(wb)
        bases_ds.append(dsb)
    wire = torch.empty((num_experts, *w0.shape), dtype=w0.dtype, device=device)
    dscale = None if ds0 is None else torch.empty((num_experts, *ds0.shape), dtype=ds0.dtype, device=device)
    for e in range(num_experts):
        b_idx, rem = divmod(e, period)
        sr = rem % rb
        sk = (rem // rb) % kb
        bw = bases_w[b_idx]
        we = torch.roll(bw, shifts=(sr, sk), dims=(0, 1)) if (sr or sk) else bw
        wire[e].copy_(we)
        if dscale is not None:
            bds = bases_ds[b_idx]
            assert bds is not None
            de = torch.roll(bds, shifts=(sr, sk), dims=(0, 1)) if (sr or sk) else bds
            dscale[e].copy_((de.float() * (1.0 + 0.02 * (e % 13))).to(bds.dtype))
    return wire, dscale


def _synthetic_moe_exl3_wire(
    fmt: str, num_experts: int, shape_n: int, shape_k: int, device: torch.device, *, seed: int = 17
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    spec = resolve_exl3_spec(fmt)
    words = 16 * spec.k2 // 2

    def _pack_base(s: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(s)
        trellis = torch.randint(
            -32768, 32768, (shape_k // 16, shape_n // 16, words), dtype=torch.int16, generator=g
        ).to(device)
        return pack_exl3_exact_wire(trellis, spec.k2)

    w0 = _pack_base(seed)
    rb, kb = int(w0.shape[0]), int(w0.shape[1])
    period = max(1, rb * kb)
    n_bases = max(1, (num_experts + period - 1) // period)
    bases = [w0] + [_pack_base(seed + b * 97) for b in range(1, n_bases)]
    wire = torch.empty((num_experts, *w0.shape), dtype=w0.dtype, device=device)
    for e in range(num_experts):
        b_idx, rem = divmod(e, period)
        sr = rem % rb
        sk = (rem // rb) % kb
        bw = bases[b_idx]
        wire[e].copy_(torch.roll(bw, shifts=(sr, sk), dims=(0, 1)) if (sr or sk) else bw)
    g_sign = torch.Generator(device="cpu").manual_seed(seed + 1009)
    su = (torch.where(torch.randint(0, 2, (num_experts, shape_k), generator=g_sign) == 0, -0.25, 0.25)).to(
        device=device, dtype=torch.float16
    )
    sv = (torch.where(torch.randint(0, 2, (num_experts, shape_n), generator=g_sign) == 0, -0.25, 0.25)).to(
        device=device, dtype=torch.float16
    )
    return wire, su, sv
