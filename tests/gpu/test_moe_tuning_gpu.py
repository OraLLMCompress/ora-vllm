"""GPU tests for MoE ABBA quick autotuning."""

from __future__ import annotations

import pytest
import torch
from gpu_helpers import (
    _make_safe_gguf_blocks,
    _rel_l2,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")



def test_moe_quick_tune_decode_and_pass_gpu() -> None:
    """Verify quick_tune_cells tunes uniform + bucketed MoE cells and GgufExactMoeExperts consumes winners."""
    from ora_vllm.kernels.exact_wire.moe import GgufExactMoeExperts
    from ora_vllm.kernels.formats.gguf.exact_wire import pack_moe_exact_wire
    from ora_vllm.kernels.tune.quick import (
        MoeDecodeTuneCell,
        MoePassTuneCell,
        tune_moe_decode_cell,
        tune_moe_pass_cell,
    )
    from ora_vllm.kernels.tune.store import (
        TuningStore,
        exact_moe_gguf_key,
        reset_store,
        set_store,
    )

    store = TuningStore()
    dec_cell = MoeDecodeTuneCell(
        family="gguf", fmt="Q1_0", shape_n=512, shape_k=512, topk=2, act_kind=1, fuse_finalize=True
    )
    bkt_cell = MoeDecodeTuneCell(
        family="gguf", fmt="Q1_0", shape_n=512, shape_k=512, topk=2, act_kind=0,
        fuse_finalize=False, e_local=2, num_experts=16, is_bucketed=True,
    )
    pass_cell = MoePassTuneCell(
        family="gguf", fmt_13="Q1_0", fmt_2="Q1_0", hidden=512, inter=512, e_local=8, topk=2
    )
    w_dec = tune_moe_decode_cell(dec_cell, store, m_grid=(1,), max_candidates=4, min_gain=0.0)
    w_bkt = tune_moe_decode_cell(bkt_cell, store, m_grid=(1,), max_candidates=3, min_gain=0.0)
    w_pass = tune_moe_pass_cell(pass_cell, store, m_grid=(16, 128), max_candidates=3, min_gain=0.0)
    assert isinstance(w_dec, dict) and isinstance(w_bkt, dict) and isinstance(w_pass, dict)
    # Every tuned M records either a winner or an explicit {"_base": True} barrier.
    sm_v = int(torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1])
    k_w2 = exact_moe_gguf_key("Q1_0", 512, 512, 2, 1, True)
    assert store.get_exact_dense(sm_v, k_w2, 1) is not None
    # Seed a deterministic nondefault winner to guarantee tuned dispatch executes accurately.
    store.put_exact_dense(sm_v, k_w2, 1, {"mode": 0, "tile_n": 128, "kT": 8, "split_k": 2, "copies": 0})

    e_cnt, hidden, inter, topk = 8, 512, 512, 2
    raw13_list, ref13_list, raw2_list, ref2_list = [], [], [], []
    for e in range(e_cnt):
        r13, w13 = _make_safe_gguf_blocks("Q1_0", 2 * inter, hidden, seed=700 + e)
        r2, w2 = _make_safe_gguf_blocks("Q1_0", hidden, inter, seed=800 + e)
        raw13_list.append(r13)
        ref13_list.append(w13)
        raw2_list.append(r2)
        ref2_list.append(w2)
    wire13, _ = pack_moe_exact_wire(torch.stack(raw13_list, dim=0), "Q1_0")
    wire2, _ = pack_moe_exact_wire(torch.stack(raw2_list, dim=0), "Q1_0")
    moe = GgufExactMoeExperts(
        fmt_13="Q1_0", fmt_2="Q1_0", wire13=wire13, dscale13=None,
        wire2=wire2, dscale2=None, hidden=hidden, inter=inter, num_experts=e_cnt,
    )
    try:
        set_store(store)
        sched1 = moe._plan_schedule(1, topk, 128, sm_v // 10, sm_version=sm_v)
        assert sched1.eff_mode_2 == 0 and sched1.sk2 == 2
        for m in (1, 16, 128):
            xm = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
            ids = torch.randint(0, e_cnt, (m, topk), device="cuda", dtype=torch.int32)
            ids[:, 1] = (ids[:, 0] + 1) % e_cnt
            wts = torch.softmax(torch.randn(m, topk, device="cuda", dtype=torch.float32), dim=-1)
            ym = moe(xm, ids, wts)
            ref_m = torch.zeros((m, hidden), device="cuda", dtype=torch.float32)
            for t in range(m):
                for ki in range(topk):
                    ei = int(ids[t, ki].item())
                    gu = xm[t].float() @ ref13_list[ei].T
                    ref_m[t] += float(wts[t, ki].item()) * ((torch.nn.functional.silu(gu[:inter]) * gu[inter:]) @ ref2_list[ei].T)
            assert _rel_l2(ym, ref_m) < 0.015
    finally:
        reset_store()
