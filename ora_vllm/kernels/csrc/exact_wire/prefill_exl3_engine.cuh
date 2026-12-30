#pragma once

// Unified Format-Agnostic Grouped MoE EXL3 FP16-MMA Prefill Engine.
//
// Portable across SM80, SM86, SM89, SM90, SM100, SM120, SM121 (native FP16 m16n8k16 MMA,
// cp.async.ca ring staging, zero SM10x tensor-core/TMA/clusters, <= 48 KiB SMEM, zero weight workspace,
// zero external <humming/...> includes).
//
// Numerical dynamic-range contract:
//   - Uniform / near-uniform finite rows across [2^-120, 2^126] (including |su| > 1 up to |x * su| <= 2^130
//     and sv == 0) remain finite and accurate via pre-multiplication 2^-10 scaling, full-row deferred
//     guard exponents, and mul3_safe_f32 output restoration.
//   - Rows mixing cancelling +-2^126 blocks with O(1) or 2^-130 blocks separated by >100 binary orders of
//     magnitude exceed single-scale FP16 dynamic range (the single row-wide exponent rounds small blocks to 0).
//
// Two kernels:
//   1. sm120_moe_had128_in_grouped<ActT, kShapeK, kT, kActKind, kGrouped, kPerChunk>:
//        - w13 shared su (kActKind=0, kGrouped=false): 1x per token
//        - w13 per-expert su (kActKind=0, kGrouped=true): gathers x[tok], applies su[expert] + fwht128_4x32_ex
//        - w2 fused SwiGLU (kActKind=1, kGrouped=true): reads y13[slot], applies silu_mul_f32 + su2[expert] +
//          fwht128_4x32_ex (no act_inter HBM buffer)
//        - w2 fused clamped ReLU^2 (kActKind=2, kGrouped=true): reads y13[slot] (stride kShapeK), applies
//          clamped_relu2_f32<ActT> + su2[expert] + fwht128_4x32_ex
//        - kPerChunk=false (prefill): computes one exact full-row guard_exponent_bidir<113> across all kShapeK
//          columns with deferred 2^-10 overflow protection, writing kExl3-permuted FP16 xh and 1D FP32 xh_pow2[row].
//        - kPerChunk=true (grouped P1 decode): computes one exact guard_exponent_bidir<113> per 256-K chunk
//          (each pair of adjacent 128-blocks), writing 2D FP32 xh_pow2[row * (kShapeK / 256) + chunk] so large
//          cancelling chunks never underflow smaller surviving chunks.
//   2. p1_prefill_exl3_kernel<Trait, ActT, kShapeN, kShapeK, kTileN, kT, kGroupedSrc, kWarpsM, kWarpsN>:
//        - 3-stage K=64 L1-cached coherent cp_async_16_ca ring buffer (6/12/24/36 KiB) + Trait::load_qtr / decode_k16_f16
//        - Keeps FP32 MMA accumulators unscaled across kEpiTok=8 s_out[8][132] scatter and linear
//          fwht128_4x32_apply_sv(ov, lane, sv, xh_pow2) -> ActT coalesced store so |sv| < 1 cancels large xh_pow2.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

// =================================================================================================
// 1. Input Pre-Transform Kernel: (Optional SwiGLU) -> su -> H_128 -> Full-Row Guard -> kExl3 FP16
// =================================================================================================

template <
    typename ActT,
    uint32_t kShapeK,
    uint32_t kT,
    uint32_t kActKind,
    bool kGrouped,
    bool kPerChunk = false>
__global__ void __launch_bounds__(exl3_had128_warps(kShapeK, kGrouped) * 32u)
sm120_moe_had128_in_grouped(
    const ActT *x,
    Exl3ActAux act_aux,
    const int32_t *meta,
    __half *__restrict__ xh,
    float *__restrict__ xh_pow2,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles,
    float clamp_limit,
    const uint8_t *su_flags = nullptr) {
  static_assert(kShapeK % 256u == 0u, "EXL3 had128_in requires kShapeK % 256 == 0");
  static_assert(kActKind <= kMoeActClampedRelu2, "unsupported EXL3 had128_in kActKind");
  constexpr bool kHasAct = (kActKind != kMoeActNone);
  constexpr bool kGatedAct = (kActKind == kMoeActSiluMul);
  static_assert(!kHasAct || kGrouped, "kActKind != 0 (w2 activation) requires kGrouped=true");

  constexpr uint32_t kNumBlocks = kShapeK / 128u;
  constexpr uint32_t kWarps = exl3_had128_warps(kShapeK, kGrouped);
  constexpr uint32_t kMaxBpw = (kNumBlocks + kWarps - 1u) / kWarps;
  constexpr bool kCacheInRegs = (kMaxBpw <= 8u);  // 1-pass for grouped K <= 8192 and dense K <= 32768

  __shared__ float s_wmax_down[kWarps];
  __shared__ float s_wmax_nodown[kWarps];
  __shared__ uint32_t s_wflags[kWarps];  // bit 0: nonfinite, bit 1: any block scaled down by 2^-10

  pdl_wait();

  uint32_t src_row = 0u;
  uint32_t dst_row = 0u;
  uint32_t expert = 0u;

  if constexpr (!kGrouped) {
    (void)meta;
    (void)topk;
    (void)e_off;
    (void)e_local;
    (void)max_tiles;
    (void)clamp_limit;
    if (act_aux.stride != 0u) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
    const uint32_t tok = blockIdx.x;
    if (tok >= m) return;
    src_row = tok;
    dst_row = tok;
    expert = 0u;
  } else {
    // Zero-dead-CTA launch: grid = (m * topk, 1, 1) -> one CTA per routed pair p.
    const uint32_t pairs = m * topk;
    const uint32_t p = blockIdx.x;
    if (p >= pairs) return;
    const uint32_t num_tiles = static_cast<uint32_t>(load_i32_coh(meta + 0));
    const uint32_t meta_max_tiles = static_cast<uint32_t>(load_i32_coh(meta + 1));
    const uint32_t meta_pairs = static_cast<uint32_t>(load_i32_coh(meta + 2));
    const uint32_t meta_kt = static_cast<uint32_t>(load_i32_coh(meta + 3));
    const uint32_t meta_e_off = static_cast<uint32_t>(load_i32_coh(meta + 4));
    const uint32_t meta_e_local = static_cast<uint32_t>(load_i32_coh(meta + 5));
    if (e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
        static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
        meta_max_tiles != max_tiles || meta_pairs != pairs || meta_kt != kT ||
        meta_e_off != e_off || meta_e_local != e_local || num_tiles > max_tiles) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
    const int32_t *tile_expert = meta + kMetaHead;
    const int32_t *tile_live = tile_expert + max_tiles;
    const int32_t *slot_of_pair = tile_live + max_tiles;
    const int32_t *pair_of_slot = slot_of_pair + pairs;
    const int32_t slot = load_i32_coh(slot_of_pair + p);
    if (slot < 0) return;  // Remote EP token (inactive on this shard)
    const uint32_t u_slot = static_cast<uint32_t>(slot);
    const uint32_t tile = u_slot / kT;
    if (tile >= num_tiles) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
    const uint32_t live = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
    expert = static_cast<uint32_t>(load_i32_coh(tile_expert + tile));
    if (expert >= e_local || live == 0u || live > kT || (u_slot - tile * kT) >= live ||
        load_i32_coh(pair_of_slot + u_slot) != static_cast<int32_t>(p)) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
    dst_row = u_slot;
    src_row = kHasAct ? dst_row : (p / topk);
  }

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  constexpr uint32_t kSrcStride = kGatedAct ? (2u * kShapeK) : kShapeK;
  const ActT *x_row = x + static_cast<size_t>(src_row) * kSrcStride;
  const bool use_su = (act_aux.su != nullptr) &&
                      (!kGrouped || su_flags == nullptr || ((__ldg(su_flags + expert) & 0x40u) == 0u));
  const size_t su_exp_off = static_cast<size_t>(expert) * act_aux.stride;

  auto compute_block = [&](uint32_t blk, float (&v)[4]) -> bool {
    const uint32_t col = blk * 128u + 4u * lane;
    if constexpr (kActKind == kMoeActSiluMul) {
      // Inter-launch PDL read of predecessor y13: L1-cached coherent ld.global (LDG.E.64, zero STRONG.GPU).
      float vg[4], vu[4];
      ActIO<ActT>::load4_coh(vg, x_row + col);
      ActIO<ActT>::load4_coh(vu, x_row + kShapeK + col);
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 4u; i++) v[i] = silu_mul_f32(vg[i], vu[i], clamp_limit);
    } else if constexpr (kActKind == kMoeActClampedRelu2) {
      ActIO<ActT>::load4_coh(v, x_row + col);
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 4u; i++) v[i] = clamped_relu2_f32<ActT>(v[i], clamp_limit);
    } else {
      ActIO<ActT>::load4_coh(v, x_row + col);
    }
    return exl3_apply_su_fwht128_4x32(
        v, use_su ? (act_aux.su + su_exp_off + col) : nullptr, lane);
  };

  __half *xh_row = xh + static_cast<size_t>(dst_row) * kShapeK;

  if constexpr (kPerChunk) {
    // Per-256-K-chunk exponent mode: kNumBlocks and kWarps are both even (kShapeK % 256 == 0),
    // so adjacent warps (wid & ~1u, wid | 1u) always hold the two 128-blocks of chunk (blk >> 1)
    // in the same loop iteration (single pass for all kShapeK, zero v_cache register pressure).
    constexpr uint32_t kNumChunks = kShapeK / 256u;
    float *pow2_row = xh_pow2 + static_cast<size_t>(dst_row) * kNumChunks;

    PRAGMA_UNROLL
    for (uint32_t b = 0u; b < kMaxBpw; b++) {
      const uint32_t blk = b * kWarps + wid;
      float vt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      bool blk_down = false;
      float blk_max = 0.0f;
      bool blk_nf = false;
      if (blk < kNumBlocks) {
        blk_down = compute_block(blk, vt);
        PRAGMA_UNROLL
        for (uint32_t i = 0u; i < 4u; i++) {
          if (!isfinite(vt[i])) blk_nf = true;
          blk_max = fmaxf(blk_max, fabsf(vt[i]));
        }
        blk_nf = (__any_sync(0xffffffffu, blk_nf) != 0);
        PRAGMA_UNROLL
        for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
          blk_max = fmaxf(blk_max, __shfl_xor_sync(0xffffffffu, blk_max, sh));
        }
      }
      if (lane == 0u) {
        s_wmax_down[wid] = (blk < kNumBlocks && blk_down) ? blk_max : 0.0f;
        s_wmax_nodown[wid] = (blk < kNumBlocks && !blk_down) ? blk_max : 0.0f;
        s_wflags[wid] =
            (blk < kNumBlocks) ? ((blk_nf ? 1u : 0u) | (blk_down ? 2u : 0u)) : 0u;
      }
      __syncthreads();

      if (blk < kNumBlocks) {
        const uint32_t partner = wid ^ 1u;
        const float ch_amax_down = fmaxf(s_wmax_down[wid], s_wmax_down[partner]);
        const float ch_amax_nodown = fmaxf(s_wmax_nodown[wid], s_wmax_nodown[partner]);
        const uint32_t ch_flags = s_wflags[wid] | s_wflags[partner];
        const bool ch_nf = ((ch_flags & 1u) != 0u);
        const bool ch_any_down = (!ch_nf) && ((ch_flags & 2u) != 0u);
        const float eff_amax =
            ch_any_down ? fmaxf(ch_amax_down, ch_amax_nodown * 9.765625e-4f) : ch_amax_nodown;
        const int e = ch_nf ? 0 : guard_exponent_bidir<113>(eff_amax);
        const int e_total = ch_nf ? 0 : (e + (ch_any_down ? 10 : 0));
        if ((wid & 1u) == 0u && lane == 0u) {
          pow2_row[blk >> 1] = pow2_f32(e_total);
          if (b + 1u == kMaxBpw && wid == 0u) {
            pdl_launch_dependents();
          }
        }
        const float down_main = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
        const float down_nodown = __uint_as_float(static_cast<uint32_t>(127 - e_total) << 23);
        const bool use_nodown = ch_any_down && !blk_down;
        const float d_blk = use_nodown ? down_nodown : down_main;
        *reinterpret_cast<uint2 *>(xh_row + blk * 128u + 4u * lane) =
            exl3_encode_perm4_f16(vt, d_blk, (e != 0 || use_nodown), lane);
      }
      if (b + 1u < kMaxBpw) {
        __syncthreads();
      }
    }
    return;
  }

  float v_cache[kCacheInRegs ? kMaxBpw : 1u][4];
  uint32_t down_mask = 0u;
  bool any_local_down = false;
  float local_amax_down = 0.0f;
  float local_amax_nodown = 0.0f;
  bool local_nf = false;

  PRAGMA_UNROLL
  for (uint32_t b = 0u; b < kMaxBpw; b++) {
    const uint32_t blk = b * kWarps + wid;
    if (blk < kNumBlocks) {
      float vt[4];
      const bool blk_down = compute_block(blk, vt);
      float blk_max = 0.0f;
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 4u; i++) {
        if (!isfinite(vt[i])) local_nf = true;
        blk_max = fmaxf(blk_max, fabsf(vt[i]));
      }
      if (blk_down) {
        any_local_down = true;
        if constexpr (kCacheInRegs) {
          down_mask |= (1u << b);
        }
        local_amax_down = fmaxf(local_amax_down, blk_max);
      } else {
        local_amax_nodown = fmaxf(local_amax_nodown, blk_max);
      }
      if constexpr (kCacheInRegs) {
        v_cache[b][0] = vt[0];
        v_cache[b][1] = vt[1];
        v_cache[b][2] = vt[2];
        v_cache[b][3] = vt[3];
      }
    }
  }

  // Full-row amax, deferred-2^-10 flag, and nonfinite reduction across all kWarps warps.
  const uint32_t warp_flags =
      ((__any_sync(0xffffffffu, local_nf) != 0) ? 1u : 0u) | (any_local_down ? 2u : 0u);
  PRAGMA_UNROLL
  for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
    local_amax_down = fmaxf(local_amax_down, __shfl_xor_sync(0xffffffffu, local_amax_down, sh));
    local_amax_nodown = fmaxf(local_amax_nodown, __shfl_xor_sync(0xffffffffu, local_amax_nodown, sh));
  }
  if (lane == 0u) {
    s_wmax_down[wid] = local_amax_down;
    s_wmax_nodown[wid] = local_amax_nodown;
    s_wflags[wid] = warp_flags;
  }
  __syncthreads();

  float row_amax_down = 0.0f;
  float row_amax_nodown = 0.0f;
  uint32_t row_flags = 0u;
  PRAGMA_UNROLL
  for (uint32_t w = 0u; w < kWarps; w++) {
    row_amax_down = fmaxf(row_amax_down, s_wmax_down[w]);
    row_amax_nodown = fmaxf(row_amax_nodown, s_wmax_nodown[w]);
    row_flags |= s_wflags[w];
  }
  const bool row_nf = ((row_flags & 1u) != 0u);
  const bool row_any_down = (!row_nf) && ((row_flags & 2u) != 0u);
  const float eff_amax =
      row_any_down ? fmaxf(row_amax_down, row_amax_nodown * 9.765625e-4f) : row_amax_nodown;
  const int e = row_nf ? 0 : guard_exponent_bidir<113>(eff_amax);
  const int e_total = row_nf ? 0 : (e + (row_any_down ? 10 : 0));
  if (threadIdx.x == 0u) {
    xh_pow2[dst_row] = pow2_f32(e_total);
    pdl_launch_dependents();
  }
  // When row_any_down: down-scaled blocks already carry 2^-10 (apply 2^-e); unscaled blocks apply 2^-(e+10).
  const float down_main = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
  const float down_nodown = __uint_as_float(static_cast<uint32_t>(127 - e_total) << 23);

  PRAGMA_UNROLL
  for (uint32_t b = 0u; b < kMaxBpw; b++) {
    const uint32_t blk = b * kWarps + wid;
    if (blk < kNumBlocks) {
      float vt[4];
      bool blk_down = false;
      if constexpr (kCacheInRegs) {
        vt[0] = v_cache[b][0];
        vt[1] = v_cache[b][1];
        vt[2] = v_cache[b][2];
        vt[3] = v_cache[b][3];
        blk_down = ((down_mask >> b) & 1u) != 0u;
      } else {
        blk_down = compute_block(blk, vt);
      }
      const bool use_nodown = row_any_down && !blk_down;
      const float d_blk = use_nodown ? down_nodown : down_main;
      *reinterpret_cast<uint2 *>(xh_row + blk * 128u + 4u * lane) =
          exl3_encode_perm4_f16(vt, d_blk, (e != 0 || use_nodown), lane);
    }
  }
}

// =================================================================================================
// 2. Native FP16-MMA Grouped MoE EXL3 Prefill Kernel (SM80..SM121, 0 Spills, <= 48 KiB SMEM)
// =================================================================================================

template <uint32_t kShapeK, uint32_t kT, uint32_t kThreads, bool kGroupedSrc>
CUDA_INLINE void stage_k64_f16(
    const __half *xh,
    const uint32_t (&my_sr)[((kT * 8u + kThreads - 1u) / kThreads)],
    uint32_t slot_base,
    uint32_t live,
    uint32_t st,
    uint2 *__restrict__ s_x_buf) {
  constexpr uint32_t kTotalVecs = kT * 8u;
  constexpr uint32_t kIters = (kTotalVecs + kThreads - 1u) / kThreads;
  const uint32_t v = threadIdx.x & 7u;
  const uint32_t ks_v = v >> 1;
  const uint32_t q_off = (v & 1u) << 1;
  const uint32_t st_col = st * 64u + v * 8u;
  PRAGMA_UNROLL
  for (uint32_t it = 0u; it < kIters; it++) {
    const uint32_t idx = it * kThreads + threadIdx.x;
    if constexpr (kTotalVecs < kIters * kThreads) {
      if (idx >= kTotalVecs) break;
    }
    const uint32_t tok = idx >> 3;
    const uint32_t mt = tok >> 3;
    const uint32_t ts = (tok & 7u) ^ ks_v;
    const bool valid = (tok < live);
    const uint32_t sr = kGroupedSrc ? (slot_base + tok) : my_sr[it];
    const __half *src = valid ? (xh + static_cast<size_t>(sr) * kShapeK + st_col) : xh;
    // Inter-launch PDL read of xh/xh2 after ACQBULK: L1-cached coherent cp.async.ca (LDGSTS.E.128, zero .CONSTANT).
    cp_async_16_ca(&s_x_buf[mt * 128u + ks_v * 32u + 4u * ts + q_off], src, valid);
  }
  cp_async_commit();
}

// Shared 3-stage K=64 cp.async.ca mainloop for uniform and multi-rate EXL3 prefill kernels.
// Caller has already primed s_x[0] and s_x[1] via stage_k64_f16.
template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    bool kGroupedSrc,
    uint32_t kWarpsM,
    uint32_t kWarpsN>
CUDA_INLINE void run_exl3_prefill_kloop(
    const __half *xh,
    const uint32_t (&my_sr)[((kT * 8u + (kWarpsM * kWarpsN * 32u) - 1u) / (kWarpsM * kWarpsN * 32u))],
    const int32_t *__restrict__ wire,
    const uint64_t *__restrict__ expert_wire_ptrs,
    uint32_t expert,
    uint32_t local_row_base,
    uint32_t slot_base,
    uint32_t live,
    uint2 (*__restrict__ s_x)[(kT / 8u) * 128u],
    float (&acc0)[(kT / 8u) / kWarpsM][4],
    float (&acc1)[(((kTileN / kWarpsN) / 16u) == 2u) ? ((kT / 8u) / kWarpsM) : 1u][4]) {
  constexpr uint32_t kRB = kShapeN / 128u;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kStEnd = 4u * kKB;
  constexpr uint32_t kThreads = kWarpsM * kWarpsN * 32u;
  constexpr uint32_t kNStrips = (kTileN / kWarpsN) / 16u;
  constexpr uint32_t kMT_warp = (kT / 8u) / kWarpsM;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t wid_m = wid / kWarpsN;
  const uint32_t wid_n = wid & (kWarpsN - 1u);
  const uint32_t mt_base = wid_m * kMT_warp;
  const uint32_t lane = threadIdx.x & 31u;

  const uint32_t warp_row_base = local_row_base + wid_n * (16u * kNStrips);
  const uint32_t rb_w = warp_row_base >> 7;
  const uint32_t r0 = warp_row_base & 127u;
  const uint32_t *expert_wire_base =
      (expert_wire_ptrs != nullptr)
          ? reinterpret_cast<const uint32_t *>(__ldg(expert_wire_ptrs + expert))
          : (reinterpret_cast<const uint32_t *>(wire) +
             static_cast<size_t>(expert * kRB) * kKB * kChunkWords);
  const uint32_t *expert_rb_wire =
      expert_wire_base + static_cast<size_t>(rb_w) * kKB * kChunkWords;

  uint32_t cur_buf = 0u;
#pragma unroll 1
  for (uint32_t kc = 0u; kc < kKB; kc++) {
    if constexpr (kKB <= 2u && kNStrips == 1u) {
      asm volatile("" : "+r"(kc));
    }
    const uint32_t *chunk_ptr = expert_rb_wire + static_cast<size_t>(kc) * kChunkWords;

    auto run_qk = [&](uint32_t qk) {
      const uint32_t st = 4u * kc + qk;
      const typename Trait::Qtr qtr0 = Trait::load_qtr(chunk_ptr, r0, lane, qk);
      typename Trait::Qtr qtr1{};
      if constexpr (kNStrips == 2u) {
        qtr1 = Trait::load_qtr(chunk_ptr, r0 + 16u, lane, qk);
      }

      if (st + 1u < kStEnd) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint32_t buf_use = cur_buf;
      cur_buf = (cur_buf == 2u) ? 0u : (cur_buf + 1u);
      const uint32_t issue_st = st + 2u;
      if (issue_st < kStEnd) {
        const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);
        stage_k64_f16<kShapeK, kT, kThreads, kGroupedSrc>(xh, my_sr, slot_base, live, issue_st, s_x[issue_buf]);
      }

      const uint2 *sx_cur = s_x[buf_use] + mt_base * 128u;
      PRAGMA_UNROLL
      for (uint32_t ks_in = 0u; ks_in < 4u; ks_in++) {
        uint32_t a0[4];
        uint32_t a1[4];
        Trait::decode_k16_f16(qtr0, lane, ks_in, a0);
        if constexpr (kNStrips == 2u) {
          Trait::decode_k16_f16(qtr1, lane, ks_in, a1);
        }
        const uint32_t sl = lane ^ (ks_in << 2);
        const uint2 *sx_ks = sx_cur + ks_in * 32u + sl;
        uint2 xv0 = sx_ks[0];
        uint2 xv1 = sx_ks[128u];
        PRAGMA_UNROLL
        for (uint32_t mt = 0u; mt < kMT_warp; mt += 2u) {
          uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
          if (mt + 2u < kMT_warp) {
            nx0 = sx_ks[(mt + 2u) * 128u];
            nx1 = sx_ks[(mt + 3u) * 128u];
          }
          const uint32_t b0[2] = {xv0.x, xv0.y};
          const uint32_t b1[2] = {xv1.x, xv1.y};
          mma_m16n8k16_f32_f16(a0, b0, acc0[mt]);
          mma_m16n8k16_f32_f16(a0, b1, acc0[mt + 1u]);
          if constexpr (kNStrips == 2u) {
            mma_m16n8k16_f32_f16(a1, b0, acc1[mt]);
            mma_m16n8k16_f32_f16(a1, b1, acc1[mt + 1u]);
          }
          xv0 = nx0;
          xv1 = nx1;
        }
      }
    };
    if constexpr (kNStrips == 2u && kMT_warp >= 8u) {
#pragma unroll 1
      for (uint32_t qk = 0u; qk < 4u; qk++) run_qk(qk);
    } else {
      PRAGMA_UNROLL
      for (uint32_t qk = 0u; qk < 4u; qk++) run_qk(qk);
    }
  }
}

// Shared EXL3 prefill epilogue (s_out scatter + H_128 + sv + xh_pow2 restore -> ActT store).
// Parameterized on (sv_expert, sv_row_base) so uniform passes (expert, global_row_base) and
// multi-rate w13 passes virtual-expert (v_expert, local_row_base) while writing global_row_base.
template <
    typename ActT,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kWarpsM,
    uint32_t kWarpsN>
CUDA_INLINE void p1_exl3_prefill_epilogue(
    ActT *__restrict__ y,
    Exl3OutAux out_aux,
    uint2 (*__restrict__ s_x)[(kT / 8u) * 128u],
    const float (&s_pow2)[kT],
    const float (&acc0)[(kT / 8u) / kWarpsM][4],
    const float (&acc1)[(((kTileN / kWarpsN) / 16u) == 2u) ? ((kT / 8u) / kWarpsM) : 1u][4],
    uint32_t sv_expert,
    uint32_t sv_row_base,
    uint32_t global_row_base,
    uint32_t slot_base,
    uint32_t live,
    uint32_t y_stride) {
  constexpr uint32_t kNStrips = (kTileN / kWarpsN) / 16u;
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kMT_warp = kMT / kWarpsM;
  constexpr uint32_t kStages = 3u;
  constexpr uint32_t kEpiTok = 8u;
  constexpr uint32_t kOutStride = 132u;
  static_assert(kEpiTok * kOutStride * sizeof(float) <= kStages * kMT * 128u * sizeof(uint2),
                "s_out[8][132] (4,224 B) must fit inside dead s_x");

  // Drain all outstanding async copies before aliasing dead s_x as float s_out[8][132].
  cp_async_wait<0>();

  float *s_out = reinterpret_cast<float *>(s_x);
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t wid_m = wid / kWarpsN;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t epi_g = lane >> 2;
  const uint32_t epi_q = lane & 3u;
  const uint32_t epi_wid_n = wid & (kWarpsN - 1u);
  const uint32_t r_in_128 = (epi_wid_n * (16u * kNStrips) + epi_g) & 127u;
  constexpr uint32_t kBlocks128 = kTileN / 128u;  // 1 or 2

#pragma unroll 1
  for (uint32_t blk128 = 0u; blk128 < kBlocks128; blk128++) {
    float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (out_aux.sv != nullptr) {
      const half *sv_ptr = out_aux.sv + static_cast<size_t>(sv_expert) * out_aux.stride +
                           sv_row_base + blk128 * 128u + 4u * lane;
      const uint2 sv_raw = load_v2_coh(reinterpret_cast<const uint2 *>(sv_ptr));
      const float2 sv01 = __half22float2(*reinterpret_cast<const __half2 *>(&sv_raw.x));
      const float2 sv23 = __half22float2(*reinterpret_cast<const __half2 *>(&sv_raw.y));
      sv_v[0] = sv01.x;
      sv_v[1] = sv01.y;
      sv_v[2] = sv23.x;
      sv_v[3] = sv23.y;
    }
    const bool my_blk = (kBlocks128 == 1u) || ((epi_wid_n >> 2) == blk128);

    PRAGMA_UNROLL
    for (uint32_t mt = 0u; mt < kMT; mt++) {
      const uint32_t base_tok = 8u * mt;
      const bool chunk_active = (base_tok < live);
      const uint32_t chunk_live = chunk_active ? min(kEpiTok, live - base_tok) : 0u;

      // Unconditional barrier: protects s_x (first iter) and previous s_out reads.
      __syncthreads();
      if (chunk_active && my_blk && (wid_m == (mt / kMT_warp))) {
        const uint32_t lmt = mt % kMT_warp;
        const uint32_t lt0 = 2u * epi_q, lt1 = lt0 + 1u;
        // Keep acc unscaled during scatter & linear fwht128_4x32_ex; apply xh_pow2
        // together with sv via mul3_safe_f32 after FWHT so |sv| < 1 cancels large xh_pow2.
        if (lt0 < chunk_live) {
          s_out[lt0 * kOutStride + r_in_128] = acc0[lmt][0];
          s_out[lt0 * kOutStride + r_in_128 + 8u] = acc0[lmt][2];
          if constexpr (kNStrips == 2u) {
            s_out[lt0 * kOutStride + r_in_128 + 16u] = acc1[lmt][0];
            s_out[lt0 * kOutStride + r_in_128 + 24u] = acc1[lmt][2];
          }
        }
        if (lt1 < chunk_live) {
          s_out[lt1 * kOutStride + r_in_128] = acc0[lmt][1];
          s_out[lt1 * kOutStride + r_in_128 + 8u] = acc0[lmt][3];
          if constexpr (kNStrips == 2u) {
            s_out[lt1 * kOutStride + r_in_128 + 16u] = acc1[lmt][1];
            s_out[lt1 * kOutStride + r_in_128 + 24u] = acc1[lmt][3];
          }
        }
      }

      // Unconditional barrier: publish s_out writes before warps 0..7 read 1 token each.
      __syncthreads();
      if (wid < chunk_live) {
        const float4 f4 = *reinterpret_cast<const float4 *>(s_out + wid * kOutStride + 4u * lane);
        float ov[4] = {f4.x, f4.y, f4.z, f4.w};
        const float pw = s_pow2[base_tok + wid];
        if (out_aux.sv != nullptr) {
          fwht128_4x32_apply_sv(ov, lane, sv_v, pw);
        } else {
          PRAGMA_UNROLL
          for (uint32_t j = 0u; j < 4u; j++) {
            ov[j] *= pw;
          }
        }
        ActT *dst = y + static_cast<size_t>(slot_base + base_tok + wid) * y_stride +
                    global_row_base + blk128 * 128u + 4u * lane;
        ActIO<ActT>::template store4<false>(dst, ov);
      }
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
#define PF_EXL3_MIN_BLOCKS_AREA 512u
#else
#define PF_EXL3_MIN_BLOCKS_AREA 1024u
#endif

template <
    class Trait,
    typename ActT,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    bool kGroupedSrc,
    uint32_t kWarpsM = 1u,
    uint32_t kWarpsN = 8u>
__global__ void __launch_bounds__(
    kWarpsM * kWarpsN * 32u,
    (kWarpsM * kWarpsN <= 8u && (kTileN / kWarpsN) * (kT / kWarpsM) <= PF_EXL3_MIN_BLOCKS_AREA) ? 2 : 1)
p1_prefill_exl3_kernel(
    const __half *xh,
    const float *xh_pow2,
    const int32_t *__restrict__ wire,
    Exl3OutAux out_aux,
    const int32_t *meta,
    ActT *__restrict__ y,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles,
    const int32_t *expert_remap,
    uint32_t remap_len,
    uint32_t y_stride,
    const uint64_t *__restrict__ expert_wire_ptrs) {
  static_assert(Trait::kPrefillIsFp16 && Trait::kOutHasHadamard,
                "p1_prefill_exl3_kernel requires an EXL3 FormatTrait");
  static_assert(kShapeN % 128u == 0u && kShapeN % kTileN == 0u && kShapeK % 256u == 0u);
  static_assert(kTileN == 128u || kTileN == 256u);
  static_assert(kT == 16u || kT == 32u || kT == 64u);
  static_assert(kWarpsM * kWarpsN == 8u, "EXL3 prefill requires 8 warps/CTA for kEpiTok=8 epilogue");
  static_assert(kWarpsM == 1u || kWarpsM == 2u);
  static_assert(kWarpsN == 4u || kWarpsN == 8u);
  static_assert(kTileN % (kWarpsN * 16u) == 0u && kT % (kWarpsM * 8u) == 0u);
  static_assert(!(kTileN == 256u && kWarpsN == 4u), "256-wide EXL3 prefill requires kWarpsN == 8");

  constexpr uint32_t kWarps = kWarpsM * kWarpsN;
  constexpr uint32_t kThreads = kWarps * 32u;
  constexpr uint32_t kNStrips = (kTileN / kWarpsN) / 16u;
  static_assert(kNStrips == 1u || kNStrips == 2u);
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kMT_warp = kMT / kWarpsM;
  static_assert(kMT_warp >= 2u && (kMT_warp & 1u) == 0u);
  constexpr uint32_t kStages = 3u;  // 6/12/24 KiB (<= 26 KiB total SMEM on SM80..SM121)

  __shared__ alignas(16) uint2 s_x[kStages][kMT * 128u];
  __shared__ uint32_t s_src_row[kGroupedSrc ? 1u : kT];
  __shared__ float s_pow2[kT];

  pdl_wait();
  if (threadIdx.x == 0u) pdl_launch_dependents();

  const uint32_t row_tile = blockIdx.x;
  const uint32_t tile = blockIdx.y;

  const uint32_t num_tiles = static_cast<uint32_t>(load_i32_coh(meta + 0));
  const uint32_t meta_max_tiles = static_cast<uint32_t>(load_i32_coh(meta + 1));
  const uint32_t meta_pairs = static_cast<uint32_t>(load_i32_coh(meta + 2));
  const uint32_t meta_kt = static_cast<uint32_t>(load_i32_coh(meta + 3));
  const uint32_t meta_e_off = static_cast<uint32_t>(load_i32_coh(meta + 4));
  const uint32_t meta_e_local = static_cast<uint32_t>(load_i32_coh(meta + 5));
  const bool has_remap = (expert_remap != nullptr);
  const uint32_t expected_span = has_remap ? remap_len : e_local;
  const uint32_t pairs = m * topk;
  if (e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
      static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
      (has_remap && (remap_len == 0u || remap_len > kRouteMaxExperts ||
                     static_cast<uint64_t>(e_off) + static_cast<uint64_t>(remap_len) > 0x7FFFFFFFu)) ||
      (!has_remap && remap_len != 0u) ||
      y_stride < kShapeN || (y_stride & 7u) != 0u ||
      meta_max_tiles != max_tiles || meta_pairs != pairs || meta_kt != kT ||
      meta_e_off != e_off || meta_e_local != expected_span || num_tiles > max_tiles) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  if (tile >= num_tiles) return;

  const int32_t *tile_expert = meta + kMetaHead;
  const int32_t *tile_live = tile_expert + max_tiles;
  const int32_t *pair_of_slot = tile_live + max_tiles + pairs;
  const uint32_t live = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
  if (live == 0u || live > kT) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  uint32_t expert = 0u;
  bool remap_bad = false;
  if (!resolve_remapped_expert(
          load_i32_coh(tile_expert + tile), expert_remap, remap_len, e_local, expert, remap_bad)) {
    if (remap_bad && threadIdx.x == 0u) __trap();
    return;
  }

  const uint32_t slot_base = tile * kT;

  constexpr uint32_t kStageIters = (kT * 8u + kThreads - 1u) / kThreads;
  uint32_t my_sr[kStageIters] = {};
  if constexpr (!kGroupedSrc) {
    if (threadIdx.x < live) {
      const uint32_t p = static_cast<uint32_t>(load_i32_coh(pair_of_slot + slot_base + threadIdx.x));
      if (p >= pairs) __trap();
      const uint32_t sr = p / topk;
      s_src_row[threadIdx.x] = sr;
      s_pow2[threadIdx.x] = load_f32_coh(xh_pow2 + sr);
    }
  } else {
    if (threadIdx.x < live) {
      s_pow2[threadIdx.x] = load_f32_coh(xh_pow2 + slot_base + threadIdx.x);
    }
  }
  __syncthreads();
  if constexpr (!kGroupedSrc) {
    PRAGMA_UNROLL
    for (uint32_t it = 0u; it < kStageIters; it++) {
      const uint32_t tok = (it * kThreads + threadIdx.x) >> 3;
      my_sr[it] = (tok < live) ? s_src_row[tok] : 0u;
    }
  }

  // Prime 3-stage K=64 cp_async_16_ca pipeline (overlapped with kc=0 qk=0 wire LDGs).
  stage_k64_f16<kShapeK, kT, kThreads, kGroupedSrc>(xh, my_sr, slot_base, live, 0u, s_x[0]);
  stage_k64_f16<kShapeK, kT, kThreads, kGroupedSrc>(xh, my_sr, slot_base, live, 1u, s_x[1]);

  const uint32_t global_row_base = row_tile * kTileN;
  float acc0[kMT_warp][4] = {};
  float acc1[(kNStrips == 2u) ? kMT_warp : 1u][4] = {};

  run_exl3_prefill_kloop<Trait, kShapeN, kShapeK, kTileN, kT, kGroupedSrc, kWarpsM, kWarpsN>(
      xh, my_sr, wire, expert_wire_ptrs, expert, global_row_base, slot_base, live, s_x, acc0, acc1);

  p1_exl3_prefill_epilogue<ActT, kTileN, kT, kWarpsM, kWarpsN>(
      y, out_aux, s_x, s_pow2, acc0, acc1, expert, global_row_base, global_row_base,
      slot_base, live, y_stride);
}

}  // namespace sm120_unified
