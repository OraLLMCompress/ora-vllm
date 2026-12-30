"""GPU tests for GGUF exact_wire MoE experts, clamped ReLU2, Q1_0, and Mode-0/Mode-2 parity."""

from __future__ import annotations

import pytest
import torch
from gpu_helpers import (
    _make_safe_gguf_blocks,
    _record_exact_wire_launches,
    _rel_l2,
)

from ora_vllm.kernels.exact_wire.native import ensure_ready as ensure_native_ready
from ora_vllm.kernels.formats.gguf.exact_wire import pack_exact_from_blocks
from ora_vllm.kernels.formats.schemas import (
    ModeloptBlockQuantWeightSchema,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")



def test_gguf_exact_moe_experts_gpu() -> None:
    """Verify GgufExactMoeExperts forward parity across decode (M=1) and prefill (M=128)."""
    from ora_vllm.kernels.exact_wire.moe import GgufExactMoeExperts

    torch.manual_seed(31)
    num_experts, hidden, inter, topk = 4, 512, 512, 2
    fmt = "Q4_K"
    raw13_list, ref13_list = [], []
    raw2_list, ref2_list = [], []
    for e in range(num_experts):
        r13, w13 = _make_safe_gguf_blocks(fmt, 2 * inter, hidden, seed=100 + e)
        r2, w2 = _make_safe_gguf_blocks(fmt, hidden, inter, seed=200 + e)
        raw13_list.append(r13)
        ref13_list.append(w13)
        raw2_list.append(r2)
        ref2_list.append(w2)

    wires13, dscales13 = zip(
        *(pack_exact_from_blocks(r, fmt, 2 * inter, hidden) for r in raw13_list), strict=True
    )
    wires2, dscales2 = zip(
        *(pack_exact_from_blocks(r, fmt, hidden, inter) for r in raw2_list), strict=True
    )
    experts = GgufExactMoeExperts(
        fmt_13=fmt,
        fmt_2=fmt,
        wire13=torch.stack(wires13, dim=0).contiguous(),
        dscale13=torch.stack(dscales13, dim=0).contiguous() if dscales13[0] is not None else None,
        wire2=torch.stack(wires2, dim=0).contiguous(),
        dscale2=torch.stack(dscales2, dim=0).contiguous() if dscales2[0] is not None else None,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
    )
    experts.prewarm_tables()

    for m in (1, 16, 128):
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
        topk_ids = torch.randint(0, num_experts, (m, topk), device="cuda", dtype=torch.int32)
        # Ensure unique experts per token
        topk_ids[:, 1] = (topk_ids[:, 0] + 1) % num_experts
        topk_weights = torch.softmax(torch.randn(m, topk, device="cuda", dtype=torch.float32), dim=-1)
        out = experts(x, topk_ids, topk_weights)

        ref = torch.zeros((m, hidden), device="cuda", dtype=torch.float32)
        xf = x.float()
        for t in range(m):
            for k_idx in range(topk):
                e = int(topk_ids[t, k_idx].item())
                w = float(topk_weights[t, k_idx].item())
                gu = xf[t] @ ref13_list[e].T
                g_val, u_val = gu[:inter], gu[inter:]
                act = torch.nn.functional.silu(g_val) * u_val
                ref[t] += w * (act @ ref2_list[e].T)
        assert _rel_l2(out, ref) < 0.015, f"MoE M={m} rel_L2={_rel_l2(out, ref):.4f}"


def test_gguf_exact_moe_clamped_relu2_and_chunked_uva_gpu() -> None:
    """Verify non-gated CLAMPED_RELU2_NO_MUL MoE across M=1..128, chunked UVA bit-parity, and CUDA graph."""
    from ora_vllm.kernels.exact_wire.moe import GgufExactMoeExperts
    from ora_vllm.plugin.uva import pack_moe_exact_wire_chunked_uva, uva_available

    torch.manual_seed(41)
    num_experts, hidden, inter, topk = 8, 512, 512, 2
    clamp_limit = 10.0
    fmt_13, fmt_2 = "IQ2_XXS", "IQ1_M"
    raw13_list, ref13_list = [], []
    raw2_list, ref2_list = [], []
    for e in range(num_experts):
        r13, w13 = _make_safe_gguf_blocks(fmt_13, inter, hidden, seed=300 + e)
        r2, w2 = _make_safe_gguf_blocks(fmt_2, hidden, inter, seed=400 + e)
        raw13_list.append(r13)
        ref13_list.append(w13)
        raw2_list.append(r2)
        ref2_list.append(w2)

    raw13_stack = torch.stack(raw13_list, dim=0)
    raw2_stack = torch.stack(raw2_list, dim=0)
    wires13, dscales13 = zip(
        *(pack_exact_from_blocks(r, fmt_13, inter, hidden) for r in raw13_list), strict=True
    )
    wires2, dscales2 = zip(
        *(pack_exact_from_blocks(r, fmt_2, hidden, inter) for r in raw2_list), strict=True
    )
    experts_gpu = GgufExactMoeExperts(
        fmt_13=fmt_13,
        fmt_2=fmt_2,
        wire13=torch.stack(wires13, dim=0).contiguous(),
        dscale13=torch.stack(dscales13, dim=0).contiguous() if dscales13[0] is not None else None,
        wire2=torch.stack(wires2, dim=0).contiguous(),
        dscale2=torch.stack(dscales2, dim=0).contiguous() if dscales2[0] is not None else None,
        hidden=hidden,
        inter=inter,
        num_experts=num_experts,
        clamp_limit=clamp_limit,
        activation="clamped_relu2",
    )
    experts_gpu.prewarm_tables()

    experts_uva = None
    if uva_available():
        schema13 = ModeloptBlockQuantWeightSchema(block_format=fmt_13)
        schema2 = ModeloptBlockQuantWeightSchema(block_format=fmt_2)
        w13_u, d13_u, _, _ = pack_moe_exact_wire_chunked_uva(
            family="gguf",
            schema=schema13,
            raw_tensors={"weight": raw13_stack.cpu()},
            shape_n=inter,
            shape_k=hidden,
            device=torch.device("cuda"),
            chunk_experts=3,
        )
        w2_u, d2_u, _, _ = pack_moe_exact_wire_chunked_uva(
            family="gguf",
            schema=schema2,
            raw_tensors={"weight": raw2_stack.cpu()},
            shape_n=hidden,
            shape_k=inter,
            device=torch.device("cuda"),
            chunk_experts=3,
        )
        assert getattr(w13_u, "_vllm_is_uva_offloaded", False)
        assert getattr(w2_u, "_vllm_is_uva_offloaded", False)
        experts_uva = GgufExactMoeExperts(
            fmt_13=fmt_13,
            fmt_2=fmt_2,
            wire13=w13_u,
            dscale13=d13_u,
            wire2=w2_u,
            dscale2=d2_u,
            hidden=hidden,
            inter=inter,
            num_experts=num_experts,
            clamp_limit=clamp_limit,
            activation="clamped_relu2",
        )
        experts_uva.prewarm_tables()

    for m in (1, 4, 16, 48, 128):
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
        topk_ids = torch.randint(0, num_experts, (m, topk), device="cuda", dtype=torch.int32)
        topk_ids[:, 1] = (topk_ids[:, 0] + 1) % num_experts
        topk_weights = torch.softmax(torch.randn(m, topk, device="cuda", dtype=torch.float32), dim=-1)
        out_gpu = experts_gpu(x, topk_ids, topk_weights)

        ref = torch.zeros((m, hidden), device="cuda", dtype=torch.float32)
        xf = x.float()
        for t in range(m):
            for k_idx in range(topk):
                e = int(topk_ids[t, k_idx].item())
                w = float(topk_weights[t, k_idx].item())
                y1 = xf[t] @ ref13_list[e].T
                clamped = (clamp_limit * torch.tanh(y1 / clamp_limit)).to(torch.bfloat16).float()
                act = torch.relu(clamped).square().to(torch.bfloat16).float()
                ref[t] += w * (act @ ref2_list[e].T)
        assert _rel_l2(out_gpu, ref) < 0.015, f"CLAMPED_RELU2 MoE M={m} rel_L2={_rel_l2(out_gpu, ref):.4f}"
        if experts_uva is not None:
            out_uva = experts_uva(x, topk_ids, topk_weights)
            assert torch.equal(out_gpu, out_uva), f"GPU vs UVA mismatch at M={m}"

    if experts_uva is not None:
        from ora_vllm.kernels.exact_wire.moe import GgufExactMoeWorkspace

        x_g = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
        ids_g = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], device="cuda", dtype=torch.int32)
        wts_g = torch.full((4, 2), 0.5, device="cuda", dtype=torch.float32)
        ws = GgufExactMoeWorkspace.allocate(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=num_experts,
            max_tokens=4,
            device=x_g.device,
            activation="clamped_relu2",
        )
        eager = experts_uva(x_g, ids_g, wts_g, workspace=ws)
        cap_out = torch.empty_like(eager)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap_out.copy_(experts_uva(x_g, ids_g, wts_g, workspace=ws))
        cap_out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(cap_out, eager)


def test_q10_moe_clamp_and_ws_i8_gpu() -> None:
    """Q1_0 exact-wire supports dense ws_i8 (native C++ launcher directly) and SwiGLU clamped MoE."""
    from ora_vllm.kernels.exact_wire.moe import GgufExactMoeExperts
    from ora_vllm.kernels.exact_wire.native import (
        encode_allow_scratch_mode,
        encode_fmt_id,
        encode_prefill_mode_id,
        ensure_native_dense_plan,
    )
    from ora_vllm.kernels.exact_wire.native import is_ready as is_native_ready
    from ora_vllm.kernels.formats.gguf.exact_wire import pack_moe_exact_wire
    from ora_vllm.kernels.ops import gguf_exact_gemm

    torch.manual_seed(23)
    ensure_native_ready()
    assert is_native_ready(), "Native C++ exact_wire launcher must build and load"
    n, k = 512, 1024
    raw, ref_w = _make_safe_gguf_blocks("Q1_0", n, k, seed=23)
    wire, dscale = pack_exact_from_blocks(raw, "Q1_0", n, k)
    assert dscale is None
    x = torch.randn(1024, k, device="cuda", dtype=torch.bfloat16) * 0.2
    ref = x.float() @ ref_w.T
    # Call native C++ launcher directly for both BF16 (M=16) and rotated INT8 scratch (M=1024)
    for mode, x_in, tol in (("bf16", x[:16], 0.01), ("int8", x, 0.02)):
        assert ensure_native_dense_plan(
            fmt="Q1_0",
            wire_n=n,
            shape_k=k,
            valid_n=n,
            has_bias=False,
            prefill_mode=mode,
            allow_scratch=True,
            device_index=int(x.device.index),
        )
        y_native = torch.ops.ora_vllm.launch_gguf_exact_dense.default(
            x_in,
            wire,
            None,
            None,
            None,
            encode_fmt_id("Q1_0"),
            encode_prefill_mode_id(mode),
            encode_allow_scratch_mode(True),
            n,
            0,
        )
        assert _rel_l2(y_native, ref[: x_in.shape[0]]) < tol
    y_i8 = gguf_exact_gemm(x, wire, None, fmt="Q1_0", prefill_mode="int8")
    assert _rel_l2(y_i8, ref) < 0.02

    e_cnt, hidden, inter, topk = 4, 512, 256, 2
    raw13_list, ref13_list, raw2_list, ref2_list = [], [], [], []
    for e in range(e_cnt):
        r13, w13 = _make_safe_gguf_blocks("Q1_0", 2 * inter, hidden, seed=100 + e)
        r2, w2 = _make_safe_gguf_blocks("Q1_0", hidden, inter, seed=200 + e)
        raw13_list.append(r13)
        ref13_list.append(w13)
        raw2_list.append(r2)
        ref2_list.append(w2)
    wire13, _ = pack_moe_exact_wire(torch.stack(raw13_list, dim=0), "Q1_0")
    wire2, _ = pack_moe_exact_wire(torch.stack(raw2_list, dim=0), "Q1_0")
    moe = GgufExactMoeExperts(
        fmt_13="Q1_0",
        fmt_2="Q1_0",
        wire13=wire13,
        dscale13=None,
        wire2=wire2,
        dscale2=None,
        hidden=hidden,
        inter=inter,
        num_experts=e_cnt,
        clamp_limit=10.0,
        activation="silu",
    )
    for m in (1, 16):
        xm = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
        ids = torch.randint(0, e_cnt, (m, topk), device="cuda", dtype=torch.int32)
        wts = torch.softmax(torch.randn(m, topk, device="cuda", dtype=torch.float32), dim=-1)
        ym = moe(xm, ids, wts)
        ref_m = torch.zeros((m, hidden), device="cuda", dtype=torch.float32)
        for t in range(m):
            for ki in range(topk):
                ei = int(ids[t, ki].item())
                gu = xm[t].float() @ ref13_list[ei].T
                g = gu[:inter].clamp(max=10.0)
                u = gu[inter:].clamp(min=-10.0, max=10.0)
                ref_m[t] += float(wts[t, ki].item()) * ((torch.nn.functional.silu(g) * u) @ ref2_list[ei].T)
        assert _rel_l2(ym, ref_m) < 0.015


@pytest.mark.parametrize("fmt", ["IQ2_XXS", "IQ1_M", "Q2_K", "Q4_K", "Q1_0"])
@pytest.mark.parametrize("mode", [0, 2])
def test_moe_direct_single_tok_mode0_and_mode2_parity(fmt: str, mode: int) -> None:
    """Direct Option B kSingleTok fast path matches FP32 reference across traits, act_kind, tile_n, and invalid IDs."""
    from ora_vllm.kernels.exact_wire.kernels import launch_p1_decode, p1_fin_sync_words
    from ora_vllm.kernels.formats.gguf.exact_wire import pack_moe_exact_wire

    torch.manual_seed(77)
    e_cnt, hidden, inter, topk, m = 4, 768, 768, 2, 1
    act_kind = 2 if (fmt == "IQ2_XXS" and mode == 2) else 1
    w13_n = (2 * inter) if act_kind == 1 else inter
    clamp = 8.0 if act_kind == 2 else 0.0
    tile_n = 64 if (fmt == "Q1_0" and mode == 0) else 128
    raw13_list, ref13_list, raw2_list, ref2_list = [], [], [], []
    for e in range(e_cnt):
        r13, w13 = _make_safe_gguf_blocks(fmt, w13_n, hidden, seed=500 + e)
        r2, w2 = _make_safe_gguf_blocks(fmt, hidden, inter, seed=600 + e)
        raw13_list.append(r13)
        ref13_list.append(w13)
        raw2_list.append(r2)
        ref2_list.append(w2)
    wire13, ds13 = pack_moe_exact_wire(torch.stack(raw13_list, dim=0), fmt)
    wire2, ds2 = pack_moe_exact_wire(torch.stack(raw2_list, dim=0), fmt)

    x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    ids = torch.tensor([[1, 3]], device="cuda", dtype=torch.int32)
    wts = torch.tensor([[0.6, 0.4]], device="cuda", dtype=torch.float32)

    split_k = 3  # exact non-power-of-2 divisor of 768 / 256 = 3 chunks
    kt = 8 if mode == 0 else 2
    pairs = m * topk
    y13 = torch.empty((pairs, w13_n), device="cuda", dtype=torch.bfloat16)
    y2 = torch.empty((pairs, hidden), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, hidden), device="cuda", dtype=torch.bfloat16)
    sp13 = torch.empty((split_k * pairs * w13_n,), device="cuda", dtype=torch.float32)
    sc13 = torch.zeros((pairs * (w13_n // tile_n),), device="cuda", dtype=torch.int32)
    sp2 = torch.empty((split_k * pairs * hidden,), device="cuda", dtype=torch.float32)
    sc2 = torch.zeros((pairs * (hidden // tile_n),), device="cuda", dtype=torch.int32)
    rb_done = torch.zeros((p1_fin_sync_words(m, hidden, tile_n),), device="cuda", dtype=torch.int32)

    launch_p1_decode(
        x, wire13, ds13, ids, None, y13, sp13, sc13,
        fmt_name=fmt, shape_n=w13_n, shape_k=hidden, m=m, topk=topk,
        e_off=0, e_local=e_cnt, max_tiles=pairs, tile_n=tile_n, mode=mode,
        split_k=split_k, act_mul=False, direct=True, kT=kt, act_kind=0,
    )
    launch_p1_decode(
        y13, wire2, ds2, ids, None, y2, sp2, sc2,
        fmt_name=fmt, shape_n=hidden, shape_k=inter, m=m, topk=topk,
        e_off=0, e_local=e_cnt, max_tiles=pairs, tile_n=tile_n, mode=mode,
        split_k=split_k, act_mul=(act_kind == 1), direct=True, kT=kt,
        clamp_limit=clamp, topk_weights=wts, rb_done=rb_done, out=out,
        fuse_finalize=True, act_kind=act_kind,
    )

    ref = torch.zeros((m, hidden), device="cuda", dtype=torch.float32)
    for ki in range(topk):
        ei = int(ids[0, ki].item())
        gu = x[0].float() @ ref13_list[ei].T
        if act_kind == 1:
            act = torch.nn.functional.silu(gu[:inter]) * gu[inter:]
        else:
            clamped = (clamp * torch.tanh(gu / clamp)).to(torch.bfloat16).float()
            act = torch.relu(clamped).square().to(torch.bfloat16).float()
        ref[0] += float(wts[0, ki].item()) * (act @ ref2_list[ei].T)
    assert _rel_l2(out, ref) < 0.015
    assert int(sc13.abs().sum().item()) == 0
    assert int(sc2.abs().sum().item()) == 0
    assert int(rb_done.abs().sum().item()) == 0

    # Out-of-range / non-local expert IDs must leave sync counters zeroed and output finite zeros.
    bad_ids = torch.tensor([[-1, 999]], device="cuda", dtype=torch.int32)
    out.fill_(1.0)
    launch_p1_decode(
        y13, wire2, ds2, bad_ids, None, y2, sp2, sc2,
        fmt_name=fmt, shape_n=hidden, shape_k=inter, m=m, topk=topk,
        e_off=0, e_local=e_cnt, max_tiles=pairs, tile_n=tile_n, mode=mode,
        split_k=split_k, act_mul=(act_kind == 1), direct=True, kT=kt,
        clamp_limit=clamp, topk_weights=wts, rb_done=rb_done, out=out,
        fuse_finalize=True, act_kind=act_kind,
    )
    assert torch.equal(out, torch.zeros_like(out))
    assert int(sc2.abs().sum().item()) == 0 and int(rb_done.abs().sum().item()) == 0


@pytest.mark.parametrize(
    ("activation", "fmt_13", "fmt_2", "clamp_limit"),
    [
        ("silu", "Q4_K", "Q4_K", 0.0),
        ("clamped_relu2", "IQ2_XXS", "IQ1_M", 10.0),
    ],
)
def test_gguf_exact_moe_precompile_launch_completeness(
    monkeypatch: pytest.MonkeyPatch,
    activation: str,
    fmt_13: str,
    fmt_2: str,
    clamp_limit: float,
) -> None:
    """Every GGUF MoE kernel launched across direct decode, grouped decode, and BF16 prefill is declared."""
    from humming.device import DeviceInfo

    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.kernels import (
        ExactWireDecodeKernel,
        ExactWireFinalizeKernel,
        ExactWirePrefillKernel,
        ExactWireRouteKernel,
        ExactWireSiluKernel,
    )
    from ora_vllm.kernels.exact_wire.moe import GgufExactMoeExperts, GgufExactMoeWorkspace
    from ora_vllm.kernels.tune.store import set_store

    monkeypatch.setenv("ORA_TUNING_USER_CACHE", "0")
    monkeypatch.delenv("ORA_TUNING_FILE", raising=False)
    set_store(None)
    try:
        torch.manual_seed(91 if activation == "silu" else 92)
        num_experts, hidden, inter, topk = 6, 512, 512, 2
        w13_n = (2 * inter) if activation == "silu" else inter
        raw13_list = [_make_safe_gguf_blocks(fmt_13, w13_n, hidden, seed=700 + e)[0] for e in range(num_experts)]
        raw2_list = [_make_safe_gguf_blocks(fmt_2, hidden, inter, seed=800 + e)[0] for e in range(num_experts)]
        wires13, dscales13 = zip(
            *(pack_exact_from_blocks(r, fmt_13, w13_n, hidden) for r in raw13_list), strict=True
        )
        wires2, dscales2 = zip(
            *(pack_exact_from_blocks(r, fmt_2, hidden, inter) for r in raw2_list), strict=True
        )
        dev = torch.device("cuda", torch.cuda.current_device())
        sm_count = int(DeviceInfo(dev).sm_count)
        arch = Arch.of(dev)

        experts = GgufExactMoeExperts(
            fmt_13=fmt_13,
            fmt_2=fmt_2,
            wire13=torch.stack(wires13, dim=0).contiguous(),
            dscale13=torch.stack(dscales13, dim=0).contiguous() if dscales13[0] is not None else None,
            wire2=torch.stack(wires2, dim=0).contiguous(),
            dscale2=torch.stack(dscales2, dim=0).contiguous() if dscales2[0] is not None else None,
            hidden=hidden,
            inter=inter,
            num_experts=num_experts,
            clamp_limit=clamp_limit,
            activation=activation,
        )
        experts.prewarm_tables()
        test_rows = (1, 4, 8, 16, 48, 128)
        ws = GgufExactMoeWorkspace.allocate(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=num_experts,
            max_tokens=max(test_rows),
            device=dev,
            activation=activation,
        )

        declared = {
            (cls, tuple(sorted(kw.items())))
            for cls, kw in experts.kernel_specs(
                topk,
                test_rows,
                sm_count=sm_count,
                sm_major=arch.sm_major,
                sm_version=arch.sm_version,
            )
        }
        all_launched: set[tuple[type, tuple[tuple[str, object], ...]]] = set()
        seen_direct = False
        seen_grouped = False
        seen_prefill = False
        for m_tok in test_rows:
            row_declared = {
                (cls, tuple(sorted(kw.items())))
                for cls, kw in experts.kernel_specs(
                    topk,
                    (m_tok,),
                    sm_count=sm_count,
                    sm_major=arch.sm_major,
                    sm_version=arch.sm_version,
                )
            }
            x = torch.randn(m_tok, hidden, device=dev, dtype=torch.bfloat16) * 0.2
            ids = torch.stack(
                [torch.randperm(num_experts, device=dev)[:topk] for _ in range(m_tok)]
            ).to(torch.int32)
            wts = torch.softmax(torch.randn(m_tok, topk, device=dev, dtype=torch.float32), dim=-1)
            with _record_exact_wire_launches(monkeypatch) as row_launched:
                experts(x, ids, wts, workspace=ws)
            assert row_launched, f"No GGUF MoE kernel launches recorded at M={m_tok} ({activation})"
            row_missing = row_launched - row_declared
            assert not row_missing, (
                f"Precompile missed launched GGUF MoE kernels at M={m_tok} ({activation}): {row_missing}"
            )
            all_launched |= row_launched
            for cls, items in row_launched:
                kw = dict(items)
                if cls is ExactWireDecodeKernel:
                    if kw.get("direct") is True:
                        seen_direct = True
                    elif kw.get("direct") is False:
                        seen_grouped = True
                elif cls is ExactWirePrefillKernel:
                    seen_prefill = True

        assert seen_direct and seen_grouped and seen_prefill, (
            f"Expected direct, grouped, and prefill launches for {activation}; "
            f"got direct={seen_direct}, grouped={seen_grouped}, prefill={seen_prefill}"
        )
        launched_classes = {cls for cls, _ in all_launched}
        expected_classes = {
            ExactWireDecodeKernel,
            ExactWireRouteKernel,
            ExactWirePrefillKernel,
            ExactWireSiluKernel,
            ExactWireFinalizeKernel,
        }
        assert expected_classes <= launched_classes, (
            f"Missing expected kernel families for {activation}: {expected_classes - launched_classes}"
        )
        missing = all_launched - declared
        assert not missing, f"Precompile missed launched GGUF MoE kernels ({activation}): {missing}"
    finally:
        set_store(None)
