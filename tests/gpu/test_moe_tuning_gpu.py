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


def test_dense_and_exl3_quick_tune_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise real GPU tune_cell (dense GGUF & EXL3) plus EXL3 MoE decode & pass tuning."""
    import ora_vllm.kernels.tune.quick.dense as dense_mod
    import ora_vllm.kernels.tune.quick.moe_decode as moe_dec_mod
    import ora_vllm.kernels.tune.quick.moe_pass as moe_pass_mod
    from ora_vllm.kernels.tune.quick import (
        MoeDecodeTuneCell,
        MoePassTuneCell,
        TuneCell,
        tune_cell,
        tune_moe_decode_cell,
        tune_moe_pass_cell,
    )
    from ora_vllm.kernels.tune.quick.timing import _time_graphed_l2_cold
    from ora_vllm.kernels.tune.store import (
        TuningStore,
        exact_dense_key,
        exact_exl3_key,
        exact_moe_exl3_key,
        exact_moe_pass_key,
    )

    timed_counts = {"dense": 0, "moe_dec": 0, "moe_pass": 0}

    def _spy(bucket: str):
        def _wrapped(*args, **kwargs):
            timed_counts[bucket] += 1
            return _time_graphed_l2_cold(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(dense_mod, "_time_graphed_l2_cold", _spy("dense"))
    monkeypatch.setattr(moe_dec_mod, "_time_graphed_l2_cold", _spy("moe_dec"))
    monkeypatch.setattr(moe_pass_mod, "_time_graphed_l2_cold", _spy("moe_pass"))

    store = TuningStore()
    sm_v = int(torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1])

    # Dense GGUF & EXL3 quick tuning: check each M independently so M=16 cannot mask M=1 rejection.
    w_dense_gguf: dict[int, dict] = {}
    for m_pt in (1, 16):
        before = timed_counts["dense"]
        w_dense_gguf.update(
            tune_cell(
                TuneCell("gguf", "Q1_0", 512, 512),
                store,
                m_grid=(m_pt,),
                max_candidates=3,
                min_gain=0.0,
            )
        )
        assert timed_counts["dense"] - before >= 2, (
            f"Expected base + valid candidate timed for dense GGUF M={m_pt}"
        )

    w_dense_exl3: dict[int, dict] = {}
    for m_pt in (1, 16):
        before = timed_counts["dense"]
        w_dense_exl3.update(
            tune_cell(
                TuneCell("exl3", "K2:mul1", 512, 512),
                store,
                m_grid=(m_pt,),
                max_candidates=3,
                min_gain=0.0,
            )
        )
        assert timed_counts["dense"] - before >= 2, (
            f"Expected base + valid candidate timed for dense EXL3 M={m_pt}"
        )
    for m_w, info in w_dense_gguf.items():
        assert store.get_exact_dense(sm_v, exact_dense_key("Q1_0", 512, 512), m_w) == info["plan"]
    for m_w, info in w_dense_exl3.items():
        assert store.get_exact_dense(sm_v, exact_exl3_key("K2:mul1", 512, 512, torch.bfloat16), m_w) == info["plan"]
    for rows in store.to_dict()["entries"].get(str(sm_v), {}).values():
        for _m, knobs in rows:
            assert knobs != {"_base": True}, f"Dense tuning must never persist _base: {knobs}"

    # EXL3 MoE decode & pass quick tuning (candidates pass validation & reach timing; store matches winners).
    w_ex_dec = tune_moe_decode_cell(
        MoeDecodeTuneCell("exl3", "K2:mul1", 512, 512, 2, act_kind=1, fuse_finalize=True),
        store,
        m_grid=(1,),
        max_candidates=3,
        min_gain=0.0,
    )
    w_ex_pass = tune_moe_pass_cell(
        MoePassTuneCell("exl3", "K2:mul1", "K2:mul1", 512, 512, 8, 2),
        store,
        m_grid=(16,),
        max_candidates=3,
        min_gain=0.0,
    )
    assert timed_counts["moe_dec"] >= 2, f"Expected valid EXL3 MoE decode candidates timed, got {timed_counts['moe_dec']}"
    assert timed_counts["moe_pass"] >= 2, f"Expected valid EXL3 MoE pass candidates timed, got {timed_counts['moe_pass']}"
    k_ex_dec = exact_moe_exl3_key("K2:mul1", 512, 512, 2, torch.bfloat16, True, True, act_kind=1)
    k_ex_pass = exact_moe_pass_key("exl3", "K2:mul1", "K2:mul1", 512, 512, 8, 2, "silu", torch.bfloat16)
    dec_row = store.get_exact_dense(sm_v, k_ex_dec, 1)
    pass_row = store.get_exact_dense(sm_v, k_ex_pass, 16)
    assert dec_row is not None and pass_row is not None
    if 1 in w_ex_dec:
        assert dec_row == w_ex_dec[1]["plan"]
    if 16 in w_ex_pass:
        assert pass_row == w_ex_pass[16]["plan"]
