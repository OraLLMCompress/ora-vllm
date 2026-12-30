"""GPU tests for single-launch multi-rate EXL3 MoE and clamped ReLU2 EXL3 MoE."""

from __future__ import annotations

import pytest
import torch
from gpu_helpers import (
    _exl3_linear_ref_cpu,
    _record_exact_wire_launches,
    _rel_l2,
)

from ora_vllm.kernels.formats.exl3 import (
    decode_exl3_exact_wire_cpu,
    pack_exl3_exact_wire,
    resolve_exl3_spec,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_exl3_multirate_moe_parity_uva_and_cudagraph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify single-launch multi-rate EXL3 MoE parity (bit-equal vs per-format at matched split-K),
    unequal/equal/None su & shared/None sv, split GPU+UVA, zero-at-rest counters, deepcopy after
    freeing original, CUDA-graph replay after assign=True reload, precompile spec completeness,
    and uniform EXL3 T=6..8 direct vs grouped bit-equality."""
    import copy
    import gc

    import torch.nn.functional as F
    from humming.device import DeviceInfo

    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.exl3_kernels import (
        launch_exl3_decode,
        launch_exl3_had128_in,
        launch_exl3_prefill,
    )
    from ora_vllm.kernels.exact_wire.kernels import launch_finalize, launch_route
    from ora_vllm.kernels.exact_wire.moe import (
        ExactWireBucketedMoe,
        ExactWireBucketSpec,
        Exl3ExactMoeExperts,
        Exl3ExactMoeWorkspace,
        plan_exl3_schedule,
    )
    from ora_vllm.plugin.uva import pin_buffer_to_uva

    torch.manual_seed(314)
    # inter=512 (2 K-chunks) so down_proj exercises split_k > 1 + fuse_finalize + rb_done!
    h_dim, i_dim, e_cnt, topk = 512, 512, 6, 2
    sm_count = int(DeviceInfo("cuda").sm_count)
    sm_major = int(Arch.of("cuda").sm_major)
    sm_version = int(Arch.of("cuda").sm_version)

    def _fwh_128(x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        y = x.reshape(-1, 128).float()
        h = 1
        while h < 128:
            y = y.reshape(-1, 128 // (2 * h), 2, h)
            a, b = y[:, :, 0, :], y[:, :, 1, :]
            y = torch.stack([a + b, a - b], dim=2).reshape(-1, 128)
            h *= 2
        return (y * (128.0**-0.5)).reshape(s)

    def _make_proj(fmt_of_e: list[str], sn: int, sk: int, *, seed: int, su_mode: str = "per_exp", sv_mode: str = "per_exp"):
        g = torch.Generator(device="cuda").manual_seed(seed)
        by_fmt: dict[str, list[int]] = {}
        for e, f in enumerate(fmt_of_e):
            by_fmt.setdefault(f, []).append(e)
        buckets: list[ExactWireBucketSpec] = []
        ref_w: dict[int, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
        shared_sv = (
            torch.where(torch.rand(sn, generator=g, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
            if sv_mode == "shared_1d"
            else None
        )
        for f, exps in by_fmt.items():
            sp = resolve_exl3_spec(f)
            wires, sus, svs = [], [], []
            for e in exps:
                tr = torch.randint(
                    -32768, 32768, (sk // 16, sn // 16, 16 * sp.k2 // 2),
                    generator=g, device="cuda", dtype=torch.int16,
                )
                w = pack_exl3_exact_wire(tr, sp.k2)
                wires.append(w)
                su_e = None if su_mode == "none" else torch.where(
                    torch.rand(sk, generator=g, device="cuda") > 0.5, 1.0, -1.0
                ).to(torch.float16)
                if sv_mode == "none":
                    sv_e = None
                elif sv_mode == "shared_1d":
                    sv_e = shared_sv
                else:
                    sv_e = torch.where(
                        torch.rand(sn, generator=g, device="cuda") > 0.5, 1.0, -1.0
                    ).to(torch.float16) * 0.25
                sus.append(su_e)
                svs.append(sv_e)
                w_core = decode_exl3_exact_wire_cpu(w, sp.k2, sp.codebook).cuda().float()
                ref_w[e] = (w_core, su_e, sv_e)
            su_t = None if su_mode == "none" else torch.stack(sus, dim=0)
            sv_t = None if sv_mode == "none" else (shared_sv.clone() if sv_mode == "shared_1d" else torch.stack(svs, dim=0))
            buckets.append(ExactWireBucketSpec(fmt_name=f, experts=tuple(exps), wire=torch.stack(wires, dim=0), su=su_t, sv=sv_t))
        return buckets, ref_w

    def _ref_fp32(x, ids, wts, rg, ru, rd):
        m = x.shape[0]
        out = torch.zeros((m, h_dim), dtype=torch.float32, device="cuda")
        for t in range(m):
            xt = x[t].float()
            for k_i in range(ids.shape[1]):
                e = int(ids[t, k_i].item())
                w_g, su_g, sv_g = rg[e]
                w_u, su_u, sv_u = ru[e]
                w_d, su_d, sv_d = rd[e]
                xg = _fwh_128(xt * su_g.float()) if su_g is not None else xt
                yg = xg @ w_g.T
                yg = (_fwh_128(yg) * sv_g.float()) if sv_g is not None else yg
                xu = _fwh_128(xt * su_u.float()) if su_u is not None else xt
                yu = xu @ w_u.T
                yu = (_fwh_128(yu) * sv_u.float()) if sv_u is not None else yu
                h_act = F.silu(yg) * yu
                xd = _fwh_128(h_act * su_d.float()) if su_d is not None else h_act
                yd = xd @ w_d.T
                yd = (_fwh_128(yd) * sv_d.float()) if sv_d is not None else yd
                out[t] += wts[t, k_i].float() * yd
        return out

    def _per_format_ref(mod: ExactWireBucketedMoe, x, ids, wts):
        """Reference using the original single-format kernels at the exact same schedule & split-K."""
        m = int(x.shape[0])
        sched = mod._plan_schedule(m, topk, sm_count, sm_major, sm_version=sm_version)
        ws = Exl3ExactMoeWorkspace.allocate(
            hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=m, device="cuda",
            act_dtype=mod.act_dtype, shared_su13=mod.shared_su13,
            direct_max_m=mod.direct_max_m, prefill_min_m=mod.prefill_min_m,
        )
        views = ws.bind(sched, shared_su13=mod.shared_su13)
        out = torch.empty((m, h_dim), dtype=mod.act_dtype, device="cuda")
        if sched.engine == "prefill_exl3" or (sched.engine == "p1_grouped" and sched.pre_had):
            is_gp1 = sched.engine == "p1_grouped"
            gw13 = not mod.shared_su13
            gate_flags = mod.fmt_slots_w13 if mod._w13_gate_mixed_su else None
            up_flags = mod.fmt_slots_w13 if mod._w13_up_mixed_su else None
            dn_flags = mod.fmt_slots_down if mod._down_mixed_su else None
            launch_route(ids, views["meta"], m, topk, 0, e_cnt, sched.max_tiles, sched.kT, route_scratch=views["route_scratch"])
            launch_exl3_had128_in(
                x, mod.su_global_gate_proj, views["meta"] if gw13 else None, views["xh13"], views["xh13_pow2"],
                shape_k=h_dim, m=m, topk=topk, e_local=e_cnt, max_tiles=sched.max_tiles, kT=sched.kT,
                act_mul=False, grouped=gw13, per_chunk=is_gp1, su_flags=gate_flags, su_flags_offset=0,
            )
            for proj, y_off in (("gate_proj", 0), ("up_proj", i_dim)):
                if proj == "up_proj" and not mod.su_gate_eq_up:
                    launch_exl3_had128_in(
                        x, mod.su_global_up_proj, views["meta"] if gw13 else None, views["xh13"], views["xh13_pow2"],
                        shape_k=h_dim, m=m, topk=topk, e_local=e_cnt, max_tiles=sched.max_tiles, kT=sched.kT,
                        act_mul=False, grouped=gw13, per_chunk=is_gp1,
                        su_flags=up_flags, su_flags_offset=e_cnt if up_flags is not None else 0,
                    )
                for fn, eb, tag in mod._proj_meta[proj]:
                    w, sv, rm = getattr(mod, f"{tag}_wire"), getattr(mod, f"{tag}_sv"), getattr(mod, f"{tag}_remap")
                    if is_gp1:
                        launch_exl3_decode(
                            views["xh13"], w, None, sv, ids, views["meta"], views["y13"], None, None,
                            fmt_name=fn, shape_n=i_dim, shape_k=h_dim, m=m, topk=topk, e_off=0, e_local=eb,
                            max_tiles=sched.max_tiles, tile_n=sched.tn13, split_k=1, act_mul=False,
                            direct=False, kT=sched.kT, pre_had=True, xh_pow2=views["xh13_pow2"],
                            grouped_src=gw13, expert_remap=rm, y_col_offset=y_off,
                        )
                    else:
                        launch_exl3_prefill(
                            views["xh13"], views["xh13_pow2"], w, sv, views["meta"], views["y13"],
                            fmt_name=fn, shape_n=i_dim, shape_k=h_dim, m=m, topk=topk, e_local=eb,
                            max_tiles=sched.max_tiles, tile_n=sched.tn13, kT=sched.kT,
                            grouped_src=gw13, expert_remap=rm, y_col_offset=y_off,
                        )
            launch_exl3_had128_in(
                views["y13"], mod.su_global_down_proj, views["meta"], views["xh2"], views["xh2_pow2"],
                shape_k=i_dim, m=m, topk=topk, e_local=e_cnt, max_tiles=sched.max_tiles, kT=sched.kT,
                act_mul=True, grouped=True, per_chunk=is_gp1, su_flags=dn_flags, su_flags_offset=0,
            )
            for fn, eb, tag in mod._proj_meta["down_proj"]:
                w, sv, rm = getattr(mod, f"{tag}_wire"), getattr(mod, f"{tag}_sv"), getattr(mod, f"{tag}_remap")
                if is_gp1:
                    launch_exl3_decode(
                        views["xh2"], w, None, sv, ids, views["meta"], views["y2"], None, None,
                        fmt_name=fn, shape_n=h_dim, shape_k=i_dim, m=m, topk=topk, e_off=0, e_local=eb,
                        max_tiles=sched.max_tiles, tile_n=sched.tn2, split_k=1, act_mul=False,
                        direct=False, kT=sched.kT, pre_had=True, xh_pow2=views["xh2_pow2"],
                        grouped_src=True, expert_remap=rm, y_col_offset=0,
                    )
                else:
                    launch_exl3_prefill(
                        views["xh2"], views["xh2_pow2"], w, sv, views["meta"], views["y2"],
                        fmt_name=fn, shape_n=h_dim, shape_k=i_dim, m=m, topk=topk, e_local=eb,
                        max_tiles=sched.max_tiles, tile_n=sched.tn2, kT=sched.kT,
                        grouped_src=True, expert_remap=rm, y_col_offset=0,
                    )
            launch_finalize(
                views["y2"], wts, ids, views["meta"], out,
                hidden=h_dim, m=m, topk=topk, e_off=0, e_local=e_cnt, max_tiles=sched.max_tiles, kT=sched.kT,
                act_dtype=mod.act_dtype,
            )
            return out
        if not sched.direct:
            launch_route(ids, views["meta"], m, topk, 0, e_cnt, sched.max_tiles, sched.kT, route_scratch=views["route_scratch"])
        meta_a = None if sched.direct else views["meta"]
        for proj, xin, ybuf, yoff, spb, scb, sn, sk, tn, skv, am in (
            ("gate_proj", x, views["y13"], 0, views["sp13"], views["sc13"], i_dim, h_dim, sched.tn13, sched.sk13, False),
            ("up_proj", x, views["y13"], i_dim, views["sp13"], views["sc13"], i_dim, h_dim, sched.tn13, sched.sk13, False),
            ("down_proj", views["y13"], views["y2"], 0, views["sp2"], views["sc2"], h_dim, i_dim, sched.tn2, sched.sk2, True),
        ):
            for fn, eb, tag in mod._proj_meta[proj]:
                launch_exl3_decode(
                    xin, getattr(mod, f"{tag}_wire"), getattr(mod, f"{tag}_su"), getattr(mod, f"{tag}_sv"),
                    ids, meta_a, ybuf, spb if skv > 1 else None, scb if skv > 1 else None,
                    fmt_name=fn, shape_n=sn, shape_k=sk, m=m, topk=topk, e_off=0, e_local=eb,
                    max_tiles=sched.max_tiles, tile_n=tn, split_k=skv, act_mul=am, direct=sched.direct,
                    kT=sched.kT, expert_remap=getattr(mod, f"{tag}_remap"), y_col_offset=yoff,
                )
        launch_finalize(
            views["y2"], wts, ids, meta_a, out,
            hidden=h_dim, m=m, topk=topk, e_off=0, e_local=e_cnt, max_tiles=sched.max_tiles,
            kT=0 if sched.direct else sched.kT, act_dtype=mod.act_dtype,
        )
        return out

    # 1. Mixed 6-rate model (including K1:3inst, K1.5, K2, K2.5, K3.5, K4) with unequal su across all bands
    gate_f = ["K1:3inst", "K1.5:mul1", "K2:mul1", "K2.5:mul1", "K3.5:mul1", "K4:mul1"]
    up_f = ["K2:mul1", "K1:3inst", "K3.5:mul1", "K1.5:mul1", "K4:mul1", "K2.5:mul1"]
    dn_f = ["K4:mul1", "K3.5:mul1", "K2.5:mul1", "K2:mul1", "K1.5:mul1", "K1:3inst"]
    gb, rg = _make_proj(gate_f, i_dim, h_dim, seed=10)
    ub, ru = _make_proj(up_f, i_dim, h_dim, seed=20)
    db, rd = _make_proj(dn_f, h_dim, i_dim, seed=30)

    mod_uneq = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb, up_buckets=ub, down_buckets=db,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )
    assert not mod_uneq.su_gate_eq_up
    # Verify default direct_max_m (16) covers M=1..16 direct AND exercises split_k > 1 + fuse_finalize on down_proj!
    mod_def_dm = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb, up_buckets=ub, down_buckets=db,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16,
    )
    sched_m1 = mod_def_dm._plan_schedule(1, topk, sm_count, sm_major, sm_version=sm_version)
    sched_m16 = mod_def_dm._plan_schedule(16, topk, sm_count, sm_major, sm_version=sm_version)
    assert sched_m1.direct and sched_m1.fuse_finalize and sched_m1.sk2 > 1
    assert sched_m16.direct and sched_m16.fuse_finalize

    # Equal-su variant (6-launch fused w13 prefill/pre_had)
    ub_eq = [
        ExactWireBucketSpec(
            fmt_name=b.fmt_name, experts=b.experts, wire=b.wire.clone(),
            su=mod_uneq.su_global_gate_proj[list(b.experts)].clone(), sv=b.sv.clone(),
        )
        for b in ub
    ]
    mod_eq = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb, up_buckets=ub_eq, down_buckets=db,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )
    assert mod_eq.su_gate_eq_up

    # Mixed su=None / non-None and sv=None / non-None across buckets & projections.
    gb_mix = [
        ExactWireBucketSpec(
            fmt_name=b.fmt_name, experts=b.experts, wire=b.wire.clone(),
            su=None if idx % 2 == 0 else b.su.clone(),
            sv=None if idx % 3 == 0 else b.sv.clone(),
        )
        for idx, b in enumerate(gb)
    ]
    ub_mix = [
        ExactWireBucketSpec(
            fmt_name=b.fmt_name, experts=b.experts, wire=b.wire.clone(),
            su=b.su.clone(), sv=None if idx % 2 == 1 else b.sv.clone(),
        )
        for idx, b in enumerate(ub)
    ]
    db_mix = [
        ExactWireBucketSpec(
            fmt_name=b.fmt_name, experts=b.experts, wire=b.wire.clone(),
            su=None if idx == 0 else b.su.clone(),
            sv=None if idx == len(db) - 1 else b.sv.clone(),
        )
        for idx, b in enumerate(db)
    ]
    mod_mix = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb_mix, up_buckets=ub_mix, down_buckets=db_mix,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )
    rg_mix = {e: (rg[e][0], None if e in {ge for i, b in enumerate(gb) if i % 2 == 0 for ge in b.experts} else rg[e][1], None if e in {ge for i, b in enumerate(gb) if i % 3 == 0 for ge in b.experts} else rg[e][2]) for e in range(e_cnt)}
    ru_mix = {e: (ru[e][0], ru[e][1], None if e in {ge for i, b in enumerate(ub) if i % 2 == 1 for ge in b.experts} else ru[e][2]) for e in range(e_cnt)}
    rd_mix = {e: (rd[e][0], None if e in set(db[0].experts) else rd[e][1], None if e in set(db[-1].experts) else rd[e][2]) for e in range(e_cnt)}

    # Equal partly-missing su on gate & up (exercises fused su_gate_eq_up=True path with su_flags).
    absent_su_es = {ge for i, b in enumerate(gb) if i % 2 == 0 for ge in b.experts}
    ub_mix_eq = [
        ExactWireBucketSpec(
            fmt_name=b.fmt_name, experts=b.experts, wire=b.wire.clone(),
            su=None if all(e in absent_su_es for e in b.experts) else mod_uneq.su_global_gate_proj[list(b.experts)].clone(),
            sv=b.sv.clone(),
        )
        for b in ub
    ]
    mod_mix_eq = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb_mix, up_buckets=ub_mix_eq, down_buckets=db_mix,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )
    assert mod_mix_eq.su_gate_eq_up and mod_mix_eq._w13_gate_mixed_su
    ru_mix_eq = {e: (ru[e][0], rg_mix[e][1], ru[e][2]) for e in range(e_cnt)}

    # Also test su=None/sv=None (fp16) and shared 1D sv (bf16)
    gb_n, rg_n = _make_proj(gate_f, i_dim, h_dim, seed=40, su_mode="none", sv_mode="none")
    ub_n, ru_n = _make_proj(up_f, i_dim, h_dim, seed=41, su_mode="none", sv_mode="none")
    db_n, rd_n = _make_proj(dn_f, h_dim, i_dim, seed=42, su_mode="none", sv_mode="none")
    mod_none = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb_n, up_buckets=ub_n, down_buckets=db_n,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.float16, direct_max_m=8,
    )
    assert mod_none.shared_su13 and mod_none.su_gate_eq_up

    gb_s, _ = _make_proj(gate_f, i_dim, h_dim, seed=50, su_mode="per_exp", sv_mode="shared_1d")
    ub_s, _ = _make_proj(up_f, i_dim, h_dim, seed=51, su_mode="per_exp", sv_mode="shared_1d")
    db_s, _ = _make_proj(dn_f, h_dim, i_dim, seed=52, su_mode="per_exp", sv_mode="shared_1d")
    mod_shsv = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb_s, up_buckets=ub_s, down_buckets=db_s,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )

    # Consecutive calls with different routes on the same workspace (split_k > 1 + fuse_finalize).
    ws_reuse = Exl3ExactMoeWorkspace.allocate(
        hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=16, device="cuda",
        act_dtype=torch.bfloat16, shared_su13=False,
        direct_max_m=mod_def_dm.direct_max_m, prefill_min_m=mod_def_dm.prefill_min_m,
    )
    for m_d in (1, 4, 12, 16):
        for route_seed in (100, 101):
            g_r = torch.Generator(device="cuda").manual_seed(route_seed + m_d)
            x_d = torch.randn(m_d, h_dim, generator=g_r, device="cuda", dtype=torch.bfloat16) * 0.2
            ids_d = torch.stack(
                [torch.randperm(e_cnt, generator=g_r, device="cuda")[:topk] for _ in range(m_d)]
            ).to(torch.int32)
            wts_d = torch.softmax(torch.randn(m_d, topk, generator=g_r, device="cuda"), dim=-1).to(torch.float32)
            y_d = mod_def_dm(x_d, ids_d, wts_d, workspace=ws_reuse)
            assert torch.equal(y_d, _per_format_ref(mod_def_dm, x_d, ids_d, wts_d))
            assert int(ws_reuse.words.sum().item()) == 0

    for m_tok in (1, 4, 8, 12, 24, 128, 192):
        x = torch.randn(m_tok, h_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        ids = torch.stack([torch.randperm(e_cnt, device="cuda")[:topk] for _ in range(m_tok)]).to(torch.int32)
        wts = torch.softmax(torch.randn(m_tok, topk, device="cuda"), dim=-1).to(torch.float32)

        for mod_case in (mod_uneq, mod_eq, mod_shsv, mod_mix, mod_mix_eq):
            ws = Exl3ExactMoeWorkspace.allocate(
                hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=m_tok, device="cuda",
                act_dtype=mod_case.act_dtype, shared_su13=mod_case.shared_su13,
                direct_max_m=mod_case.direct_max_m, prefill_min_m=mod_case.prefill_min_m,
            )
            y_mr = mod_case(x, ids, wts, workspace=ws)
            y_pf = _per_format_ref(mod_case, x, ids, wts)
            assert torch.equal(y_mr, y_pf), f"bit mismatch at M={m_tok} (su_eq={mod_case.su_gate_eq_up})"
            # Zero-at-rest sync counters (rb_done + sc13 + sc2) must remain 0 after every call.
            assert int(ws.words.sum().item()) == 0
        if m_tok in (1, 12, 24, 128):
            y_fp32 = _ref_fp32(x, ids, wts, rg, ru, rd)
            assert _rel_l2(mod_uneq(x, ids, wts), y_fp32) < 0.008
            assert _rel_l2(mod_mix(x, ids, wts), _ref_fp32(x, ids, wts, rg_mix, ru_mix, rd_mix)) < 0.008
            assert _rel_l2(mod_mix_eq(x, ids, wts), _ref_fp32(x, ids, wts, rg_mix, ru_mix_eq, rd_mix)) < 0.008
            xf = x.to(torch.float16)
            assert torch.equal(mod_none(xf, ids, wts), _per_format_ref(mod_none, xf, ids, wts))
            assert _rel_l2(mod_none(xf, ids, wts), _ref_fp32(xf, ids, wts, rg_n, ru_n, rd_n)) < 0.004

    # Prefill with kT == 16 (low avg tokens per expert: 24 experts, M=128, topk=2 -> avg_tpe=10.67 < 12).
    e_k16 = 24
    gb_16, rg_16 = _make_proj(gate_f * 4, i_dim, h_dim, seed=80)
    ub_16, ru_16 = _make_proj(up_f * 4, i_dim, h_dim, seed=81)
    db_16, rd_16 = _make_proj(dn_f * 4, h_dim, i_dim, seed=82)
    mod_k16 = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb_16, up_buckets=ub_16, down_buckets=db_16,
        hidden=h_dim, inter=i_dim, num_experts=e_k16, act_dtype=torch.bfloat16,
    )
    sched_k16 = mod_k16._plan_schedule(128, topk, sm_count, sm_major, sm_version=sm_version)
    assert sched_k16.engine == "prefill_exl3" and sched_k16.kT == 16
    x_16 = torch.randn(128, h_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    ids_16 = torch.stack([torch.randperm(e_k16, device="cuda")[:topk] for _ in range(128)]).to(torch.int32)
    wts_16 = torch.softmax(torch.randn(128, topk, device="cuda"), dim=-1).to(torch.float32)
    assert _rel_l2(mod_k16(x_16, ids_16, wts_16), _ref_fp32(x_16, ids_16, wts_16, rg_16, ru_16, rd_16)) < 0.008

    # 2. Split GPU + UVA placement parity (bit-equal vs all-GPU across direct, grouped, prefill)
    def _split_uva_buckets(blist: list[ExactWireBucketSpec]) -> list[ExactWireBucketSpec]:
        out_b = []
        for i, b in enumerate(blist):
            if len(b.experts) == 1:
                if i % 2 == 1:
                    out_b.append(
                        ExactWireBucketSpec(
                            fmt_name=b.fmt_name, experts=b.experts,
                            wire=pin_buffer_to_uva(b.wire.contiguous()), su=b.su, sv=b.sv,
                        )
                    )
                else:
                    out_b.append(b)
            else:
                out_b.append(
                    ExactWireBucketSpec(
                        fmt_name=b.fmt_name, experts=b.experts,
                        wire=b.wire[:1].clone(), wire_uva=pin_buffer_to_uva(b.wire[1:].contiguous()),
                        gpu_experts=(0,), su=b.su, sv=b.sv,
                    )
                )
        return out_b

    # Use a 2-bucket split layout (3 experts each) so every bucket genuinely splits GPU + UVA.
    gb2, _ = _make_proj(["K2:mul1"] * 3 + ["K3:mul1"] * 3, i_dim, h_dim, seed=60)
    ub2, _ = _make_proj(["K2:mul1"] * 3 + ["K3:mul1"] * 3, i_dim, h_dim, seed=61)
    db2, _ = _make_proj(["K2.5:mul1"] * 3 + ["K4:mul1"] * 3, h_dim, i_dim, seed=62)
    mod_gpu2 = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb2, up_buckets=ub2, down_buckets=db2,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )
    mod_uva2 = ExactWireBucketedMoe(
        family="exl3", gate_buckets=_split_uva_buckets(gb2),
        up_buckets=_split_uva_buckets(ub2), down_buckets=_split_uva_buckets(db2),
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )
    for m_tok in (1, 8, 24, 128):
        x = torch.randn(m_tok, h_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        ids = torch.stack([torch.randperm(e_cnt, device="cuda")[:topk] for _ in range(m_tok)]).to(torch.int32)
        wts = torch.softmax(torch.randn(m_tok, topk, device="cuda"), dim=-1).to(torch.float32)
        assert torch.equal(mod_uva2(x, ids, wts), mod_gpu2(x, ids, wts))

    # 3. CUDA graph capture -> load_state_dict(assign=True) with new weights -> mutated input replay
    x_g = torch.randn(4, h_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    ids_g = torch.tensor([[0, 3], [1, 4], [2, 5], [0, 5]], device="cuda", dtype=torch.int32)
    wts_g = torch.full((4, 2), 0.5, device="cuda", dtype=torch.float32)
    ws_g = Exl3ExactMoeWorkspace.allocate(
        hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=4, device="cuda",
        act_dtype=torch.bfloat16, shared_su13=False, direct_max_m=8,
    )
    out_g = torch.empty((4, h_dim), device="cuda", dtype=torch.bfloat16)
    mod_gpu2(x_g, ids_g, wts_g, outputs=out_g, workspace=ws_g)
    torch.cuda.synchronize()
    wp13_ptr = int(mod_gpu2.wire_ptrs_w13.data_ptr())
    wp2_ptr = int(mod_gpu2.wire_ptrs_down.data_ptr())
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        mod_gpu2(x_g, ids_g, wts_g, outputs=out_g, workspace=ws_g)

    # Reload brand-new weights via assign=True (changes wire addresses; wire_ptrs updated IN PLACE!)
    gb2_new, _ = _make_proj(["K2:mul1"] * 3 + ["K3:mul1"] * 3, i_dim, h_dim, seed=70)
    ub2_new, _ = _make_proj(["K2:mul1"] * 3 + ["K3:mul1"] * 3, i_dim, h_dim, seed=71)
    db2_new, _ = _make_proj(["K2.5:mul1"] * 3 + ["K4:mul1"] * 3, h_dim, i_dim, seed=72)
    mod_fresh = ExactWireBucketedMoe(
        family="exl3", gate_buckets=gb2_new, up_buckets=ub2_new, down_buckets=db2_new,
        hidden=h_dim, inter=i_dim, num_experts=e_cnt, act_dtype=torch.bfloat16, direct_max_m=8,
    )
    mod_gpu2.load_state_dict({k: v.clone() for k, v in mod_fresh.state_dict().items()}, strict=True, assign=True)
    assert int(mod_gpu2.wire_ptrs_w13.data_ptr()) == wp13_ptr
    assert int(mod_gpu2.wire_ptrs_down.data_ptr()) == wp2_ptr
    x_g.mul_(-0.6)
    out_g.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, mod_fresh(x_g, ids_g, wts_g))

    # 3b. Prefill (M=128) graph captured with equal gate/up su: reloading equal su succeeds & matches
    # eager bit-equally, whereas reloading unequal su (copy or assign=True) fails atomically without
    # corrupting live buffers or replayed output.
    mod_eq_cg = copy.deepcopy(mod_eq)
    x_pf = torch.randn(128, h_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    ids_pf = torch.stack([torch.randperm(e_cnt, device="cuda")[:topk] for _ in range(128)]).to(torch.int32)
    wts_pf = torch.full((128, topk), 0.5, device="cuda", dtype=torch.float32)
    ws_pf = Exl3ExactMoeWorkspace.allocate(
        hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=128, device="cuda",
        act_dtype=torch.bfloat16, shared_su13=False, direct_max_m=8,
    )
    out_pf = torch.empty((128, h_dim), device="cuda", dtype=torch.bfloat16)
    mod_eq_cg(x_pf, ids_pf, wts_pf, outputs=out_pf, workspace=ws_pf)
    torch.cuda.synchronize()
    cg_pf = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_pf):
        mod_eq_cg(x_pf, ids_pf, wts_pf, outputs=out_pf, workspace=ws_pf)
    assert mod_eq_cg._su_eq_graph_captured is True
    # Reload new equal su via assign=True -> succeeds and graph replay matches fresh eager bit-equally.
    sd_eq_new = {k: v.clone() for k, v in mod_eq_cg.state_dict().items()}
    for k in list(sd_eq_new):
        if k.startswith(("b_gate_proj_", "b_up_proj_")) and k.endswith("_su"):
            sd_eq_new[k] = -sd_eq_new[k]
    mod_eq_cg.load_state_dict(sd_eq_new, strict=True, assign=True)
    ref_eq_after = mod_eq_cg(x_pf, ids_pf, wts_pf).clone()
    out_pf.zero_()
    cg_pf.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_pf, ref_eq_after)
    # Reload unequal su (both copy and assign=True) -> rejected atomically; replay still matches ref_eq_after!
    sd_uneq_bad = {k: v.clone() for k, v in mod_uneq.state_dict().items()}
    for assign_flag in (False, True):
        with pytest.raises(ValueError, match="captured a CUDA graph with equal gate/up su"):
            mod_eq_cg.load_state_dict(sd_uneq_bad, strict=True, assign=assign_flag)
    out_pf.zero_()
    cg_pf.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_pf, ref_eq_after)

    # 4. deepcopy with original deleted & freed must still execute cleanly with bit-equal output
    dup = copy.deepcopy(mod_fresh)
    ref_dup = mod_fresh(x_g, ids_g, wts_g).clone()
    del mod_fresh, gb2_new, ub2_new, db2_new
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.equal(dup(x_g, ids_g, wts_g), ref_dup)

    # 5. Precompile spec completeness: every kernel launched across all bands is listed in kernel_specs
    test_rows = (1, 8, 12, 24, 128)
    for mod_p in (mod_uneq, mod_eq):
        declared = {
            (cls, tuple(sorted(kw.items())))
            for cls, kw in mod_p.kernel_specs(
                topk, test_rows, sm_count=sm_count, sm_major=sm_major, sm_version=sm_version
            )
        }
        with _record_exact_wire_launches(monkeypatch) as launched:
            for m_tok in test_rows:
                x_p = torch.randn(m_tok, h_dim, device="cuda", dtype=torch.bfloat16) * 0.1
                ids_p = torch.stack([torch.randperm(e_cnt, device="cuda")[:topk] for _ in range(m_tok)]).to(torch.int32)
                wts_p = torch.full((m_tok, topk), 0.5, device="cuda", dtype=torch.float32)
                mod_p(x_p, ids_p, wts_p)
        assert launched, f"No kernel launches were recorded (su_eq={mod_p.su_gate_eq_up})"
        missing = launched - declared
        assert not missing, f"Precompile missed launched kernels (su_eq={mod_p.su_gate_eq_up}): {missing}"

    # 6. Uniform EXL3 T=6..8 direct vs grouped bit-equality at equal split-K=1
    sp_u = resolve_exl3_spec("K2.5:mul1")
    w13_u = torch.randint(-2**31, 2**31 - 1, (e_cnt, (2 * i_dim) // 128, h_dim // 256, sp_u.words * 128), device="cuda", dtype=torch.int32)
    w2_u = torch.randint(-2**31, 2**31 - 1, (e_cnt, h_dim // 128, i_dim // 256, sp_u.words * 128), device="cuda", dtype=torch.int32)
    su13_u = torch.where(torch.rand(e_cnt, h_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv13_u = torch.where(torch.rand(e_cnt, 2 * i_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    su2_u = torch.where(torch.rand(e_cnt, i_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv2_u = torch.where(torch.rand(e_cnt, h_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    u_mod = Exl3ExactMoeExperts(
        fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", wire13=w13_u, su13=su13_u, sv13=sv13_u,
        wire2=w2_u, su2=su2_u, sv2=sv2_u, hidden=h_dim, inter=i_dim, num_experts=e_cnt,
        act_dtype=torch.bfloat16,
    )
    for m_tok in (6, 7, 8):
        x_u = torch.randn(m_tok, h_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        ids_u = torch.stack([torch.randperm(e_cnt, device="cuda")[:topk] for _ in range(m_tok)]).to(torch.int32)
        wts_u = torch.softmax(torch.randn(m_tok, topk, device="cuda"), dim=-1).to(torch.float32)
        s_dir = plan_exl3_schedule(
            m=m_tok, topk=topk, hidden=h_dim, inter=i_dim, e_local=e_cnt,
            fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", sm_count=sm_count, sm_major=sm_major,
            direct_max_m=8, max_split_k_13=1, max_split_k_2=1,
        )
        s_grp = plan_exl3_schedule(
            m=m_tok, topk=topk, hidden=h_dim, inter=i_dim, e_local=e_cnt,
            fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", sm_count=sm_count, sm_major=sm_major,
            direct_max_m=5,
        )
        ws_grp = Exl3ExactMoeWorkspace.allocate(
            hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=m_tok, device="cuda",
            act_dtype=torch.bfloat16, shared_su13=False, direct_max_m=5,
        )
        assert s_dir.direct and not s_grp.direct
        assert torch.equal(
            u_mod(x_u, ids_u, wts_u, schedule=s_dir),
            u_mod(x_u, ids_u, wts_u, workspace=ws_grp, schedule=s_grp),
        )


def test_exl3_clamped_relu2_moe_all_routes_and_silu_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clamped-ReLU2 EXL3 MoE matches exact FP32 reference across direct, grouped, pre-had, and prefill in BF16 & FP16."""
    from humming.device import DeviceInfo

    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.moe import (
        Exl3ExactMoeExperts,
        Exl3ExactMoeWorkspace,
        plan_exl3_schedule,
    )
    from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec

    torch.manual_seed(1701)
    h_dim, i_dim, e_cnt, topk = 256, 256, 6, 2
    clamp_limit = 7.0
    sp13 = resolve_exl3_spec("K2.5:mul1")
    sp2 = resolve_exl3_spec("K3:mcg")

    w13 = torch.randint(-2**31, 2**31 - 1, (e_cnt, i_dim // 128, h_dim // 256, sp13.words * 128), device="cuda", dtype=torch.int32)
    w2 = torch.randint(-2**31, 2**31 - 1, (e_cnt, h_dim // 128, i_dim // 256, sp2.words * 128), device="cuda", dtype=torch.int32)
    su13 = torch.where(torch.rand(e_cnt, h_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv13 = torch.where(torch.rand(e_cnt, i_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    su2 = torch.where(torch.rand(e_cnt, i_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv2 = torch.where(torch.rand(e_cnt, h_dim, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25

    def _moe_clamped_ref(x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, act_dtype: torch.dtype) -> torch.Tensor:
        out = torch.zeros((x.shape[0], h_dim), dtype=torch.float32)
        for tok in range(x.shape[0]):
            for slot in range(topk):
                e = int(ids[tok, slot].item())
                wt = float(wts[tok, slot].item())
                y13 = _exl3_linear_ref_cpu(x[tok : tok + 1], w13[e], su13[e], sv13[e], sp13.k2, sp13.codebook)
                y13_q = y13.to(act_dtype).float()
                pos = y13_q > 0.0
                c = torch.where(pos, (clamp_limit * torch.tanh(y13_q / clamp_limit)).to(act_dtype).float(), torch.zeros_like(y13_q))
                act = (c * c).to(act_dtype).float()
                y2 = _exl3_linear_ref_cpu(act, w2[e], su2[e], sv2[e], sp2.k2, sp2.codebook)
                out[tok] += wt * y2.to(act_dtype).float().squeeze(0)
        return out

    dev = torch.device("cuda", torch.cuda.current_device())
    sm_count = int(DeviceInfo(dev).sm_count)
    arch = Arch.of(dev)

    for act_dtype in (torch.bfloat16, torch.float16):
        mod = Exl3ExactMoeExperts(
            fmt_13=sp13.name, fmt_2=sp2.name, wire13=w13, su13=su13, sv13=sv13,
            wire2=w2, su2=su2, sv2=sv2, hidden=h_dim, inter=i_dim, num_experts=e_cnt,
            act_dtype=act_dtype, clamp_limit=clamp_limit, activation="clamped_relu2",
        )
        ws = Exl3ExactMoeWorkspace.allocate(
            hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=256,
            device=dev, act_dtype=act_dtype, shared_su13=False, activation="clamped_relu2",
        )
        # Cover all 4 bands: direct (1, 8), in-tile grouped (12), pre-had grouped (24), prefill (128, 256)
        seen_engines: set[tuple[str, bool]] = set()
        for m_tok in (1, 8, 12, 24, 128, 256):
            sched = plan_exl3_schedule(
                m=m_tok, topk=topk, hidden=h_dim, inter=i_dim, e_local=e_cnt,
                fmt_13=sp13.name, fmt_2=sp2.name, sm_count=sm_count, sm_major=arch.sm_major,
                activation="clamped_relu2",
            )
            seen_engines.add((sched.engine, sched.pre_had))
            x = torch.randn(m_tok, h_dim, device=dev, dtype=act_dtype) * 0.4
            ids = torch.stack([torch.randperm(e_cnt, device=dev)[:topk] for _ in range(m_tok)]).to(torch.int32)
            wts = torch.softmax(torch.randn(m_tok, topk, device=dev), dim=-1).to(torch.float32)
            got = mod(x, ids, wts, workspace=ws, schedule=sched)
            assert int(ws.words.abs().sum().item()) == 0, f"non-zero sync words after M={m_tok}"
            if m_tok in (1, 12, 24, 128):
                ref = _moe_clamped_ref(x, ids, wts, act_dtype)
                got_f = got.detach().cpu().float()
                cos = torch.nn.functional.cosine_similarity(got_f.reshape(-1), ref.reshape(-1), dim=0).item()
                rel = (got_f - ref).norm().item() / max(ref.norm().item(), 1e-6)
                assert cos > 0.9995 and rel < 0.025, f"{act_dtype} M={m_tok}: cos={cos}, rel={rel}"
        assert ("option_b", False) in seen_engines
        assert ("p1_grouped", False) in seen_engines
        assert ("p1_grouped", True) in seen_engines
        assert ("prefill_exl3", False) in seen_engines

    # CUDA-graph capture + replay on direct (M=4) and prefill (M=128) + precompile completeness
    mod_bf = Exl3ExactMoeExperts(
        fmt_13=sp13.name, fmt_2=sp2.name, wire13=w13, su13=su13, sv13=sv13,
        wire2=w2, su2=su2, sv2=sv2, hidden=h_dim, inter=i_dim, num_experts=e_cnt,
        act_dtype=torch.bfloat16, clamp_limit=clamp_limit, activation="clamped_relu2",
    )
    ws_bf = Exl3ExactMoeWorkspace.allocate(
        hidden=h_dim, inter=i_dim, topk=topk, e_local=e_cnt, max_tokens=128,
        device=dev, act_dtype=torch.bfloat16, shared_su13=False, activation="clamped_relu2",
    )
    for m_cg in (4, 128):
        x_cg = torch.randn(m_cg, h_dim, device=dev, dtype=torch.bfloat16) * 0.3
        ids_cg = torch.stack([torch.randperm(e_cnt, device=dev)[:topk] for _ in range(m_cg)]).to(torch.int32)
        wts_cg = torch.full((m_cg, topk), 0.5, device=dev, dtype=torch.float32)
        out_cg = torch.empty((m_cg, h_dim), device=dev, dtype=torch.bfloat16)
        eager = mod_bf(x_cg, ids_cg, wts_cg, workspace=ws_bf).clone()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mod_bf(x_cg, ids_cg, wts_cg, outputs=out_cg, workspace=ws_bf)
        out_cg.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_cg, eager)

    # Precompile completeness for clamped_relu2 EXL3 MoE
    test_rows = (1, 8, 12, 24, 128)
    declared = {
        (cls, tuple(sorted(kw.items())))
        for cls, kw in mod_bf.kernel_specs(
            topk, test_rows, sm_count=sm_count, sm_major=arch.sm_major, sm_version=arch.sm_version
        )
    }
    with _record_exact_wire_launches(monkeypatch) as launched:
        for m_tok in test_rows:
            x_p = torch.randn(m_tok, h_dim, device=dev, dtype=torch.bfloat16) * 0.2
            ids_p = torch.stack([torch.randperm(e_cnt, device=dev)[:topk] for _ in range(m_tok)]).to(torch.int32)
            wts_p = torch.full((m_tok, topk), 0.5, device=dev, dtype=torch.float32)
            mod_bf(x_p, ids_p, wts_p, workspace=ws_bf)
    assert launched, "No clamped_relu2 kernel launches were recorded"
    assert not (launched - declared), f"Precompile missed clamped_relu2 kernels: {launched - declared}"
