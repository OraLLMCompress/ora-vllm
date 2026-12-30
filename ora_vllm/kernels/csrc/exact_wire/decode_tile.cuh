#pragma once

// Shared decode tile computation boundary and portable SM70+ (SM75..SM121) sync primitives
// used by p1_engine.cuh (P1 grouped & Option B 2-launch decode). Zero format conditionals,
// zero early returns inside tile helpers, and engine-owned LUT table staging.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

// =================================================================================================
// 1. Portable SM70+ (SM75..SM121) GPU-Scope Sync & Coherent Load/Store Primitives (Option B / PDL)
// =================================================================================================

CUDA_INLINE void st_relaxed_gpu_u32(uint32_t *ptr, uint32_t val) {
  asm volatile("st.global.relaxed.gpu.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}

CUDA_INLINE uint32_t atom_add_acq_rel_gpu_u32(uint32_t *ptr, uint32_t val) {
  uint32_t prev = 0u;
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;\n"
               : "=r"(prev)
               : "l"(ptr), "r"(val)
               : "memory");
  return prev;
}

template <uint32_t kShapeN, uint32_t kSplitK, typename ActT = __nv_bfloat16>
CUDA_INLINE void store_partial_or_out_cg(
    ActT *y,
    float *__restrict__ split_partials,
    uint32_t slot,
    uint32_t row,
    float val,
    uint32_t split_idx,
    uint32_t max_slots) {
  const size_t idx = static_cast<size_t>(slot) * kShapeN + row;
  if constexpr (kSplitK == 1u) {
    ActIO<ActT>::store_cg(y + idx, ActIO<ActT>::from_f32_rn(val));
  } else {
    const size_t slot_stride = static_cast<size_t>(max_slots) * kShapeN;
    store_f32_cg(split_partials + static_cast<size_t>(split_idx) * slot_stride + idx, val);
  }
}

template <uint32_t kShapeN, uint32_t kSplitK, typename ActT = __nv_bfloat16>
CUDA_INLINE void reduce_splitk_val_cg(
    ActT *y,
    const float *__restrict__ split_partials,
    uint32_t slot,
    uint32_t row,
    uint32_t max_slots) {
  const size_t idx = static_cast<size_t>(slot) * kShapeN + row;
  const size_t slot_stride = static_cast<size_t>(max_slots) * kShapeN;
  float sum = 0.0f;
  PRAGMA_UNROLL
  for (uint32_t s = 0u; s < kSplitK; s++) {
    sum += load_f32_cg(split_partials + static_cast<size_t>(s) * slot_stride + idx);
  }
  ActIO<ActT>::store_cg(y + idx, ActIO<ActT>::from_f32_rn(sum));
}

// =================================================================================================
// 2. Shared Decode Tile Geometry & Activation Prep (Zero Format Conditionals, Zero Early Returns)
// =================================================================================================

enum class TokenSrc : uint32_t {
  kMoERouted = 0u,
  kDense = 1u,
};

template <uint32_t kTileN, uint32_t kT, uint32_t kMode>
struct DecodeTileGeom {
  static constexpr uint32_t kWarps = (kMode == 2u) ? (kTileN / 32u) : (kTileN / 16u);
  static constexpr uint32_t kMT = (kMode == 0u) ? (kT / 8u) : 1u;
  static constexpr uint32_t kSmemBufs = (kMT <= 4u) ? 2u : 1u;
  static constexpr uint32_t kSmemXCount = (kMode == 0u) ? (kMT * 16u * 32u) : (2u * 64u);
};

template <class Trait, uint32_t kT, uint32_t kMode, uint32_t kWarps, uint32_t kSmemBufs>
CUDA_INLINE void zero_padded_p1_smem(
    uint32_t live,
    uint2 (*__restrict__ s_x)[(kMode == 0u) ? ((kT / 8u) * 16u * 32u) : (2u * 64u)],
    float (*__restrict__ s_sum)[kT][(Trait::kMinGroups > 0u) ? Trait::kMinGroups : 1u],
    float (*__restrict__ s_pow2)[kT]) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  for (uint32_t tok = wid; tok < kT; tok += kWarps) {
    if (tok < live) continue;
    PRAGMA_UNROLL
    for (uint32_t b = 0u; b < kSmemBufs; b++) {
      if constexpr (kMode == 0u) {
        const uint32_t q = lane & 3u, ks0 = lane >> 2;
        const uint32_t mt = tok >> 3, t_in_mt = tok & 7u;
        const uint32_t ts = (kT > 8u) ? (t_in_mt ^ ks0) : t_in_mt;
        s_x[b][mt * 512u + ks0 * 32u + 4u * ts + q] = make_uint2(0u, 0u);
        s_x[b][mt * 512u + (ks0 + 8u) * 32u + 4u * ts + q] = make_uint2(0u, 0u);
      } else {
        s_x[b][tok * 64u + 2u * lane] = make_uint2(0u, 0u);
        s_x[b][tok * 64u + 2u * lane + 1u] = make_uint2(0u, 0u);
      }
      if constexpr (Trait::kMinGroups > 0u) {
        if (lane < Trait::kMinGroups) s_sum[b][tok][lane] = 0.0f;
      }
      if (lane == 0u) s_pow2[b][tok] = 1.0f;
    }
  }
}

template <bool kPreHad, typename ActT>
struct SelectDecodeInAct {
  using type = ActT;
};

template <typename ActT>
struct SelectDecodeInAct<true, ActT> {
  using type = __half;
};

template <
    class Trait,
    uint32_t kShapeK,
    uint32_t kT,
    uint32_t kMode,
    uint32_t kWarps,
    bool kActMul,
    typename ActT = __nv_bfloat16,
    typename ActAuxT = const void *,
    bool kPreHad = false,
    TokenSrc kTokenSrc = TokenSrc::kMoERouted,
    uint32_t kActKind = kActMul ? kMoeActSiluMul : kMoeActNone>
CUDA_INLINE void prepare_p1_chunk(
    const typename SelectDecodeInAct<kPreHad, ActT>::type *x,
    ActAuxT act_aux,
    const int32_t *pair_of_slot,
    uint32_t expert,
    uint32_t tile,
    uint32_t live,
    uint32_t m,
    uint32_t topk,
    uint32_t kc,
    float clamp_limit,
    uint2 *__restrict__ s_x,
    float (*__restrict__ s_sum)[(Trait::kMinGroups > 0u) ? Trait::kMinGroups : 1u],
    float *__restrict__ s_pow2) {
  static_assert(!(kMode == 2u && Trait::kActKOrder == KOrder::kExl3),
                "KOrder::kExl3 requires Mode 0");
  constexpr bool kHasAct = (kActKind != kMoeActNone);
  constexpr bool kGatedAct = (kActKind == kMoeActSiluMul);
  static_assert(!kPreHad || (!kHasAct && kMode == 0u && Trait::kActKOrder == KOrder::kExl3),
                "kPreHad requires Mode 0 EXL3 with kActKind=kMoeActNone");
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  constexpr uint32_t kRowStride = kGatedAct ? (2u * kShapeK) : kShapeK;
  const uint32_t pairs = m * topk;

  if constexpr (kPreHad) {
    (void)expert;
    (void)clamp_limit;
    (void)s_sum;
    constexpr uint32_t kNumChunks = kShapeK / 256u;
    for (uint32_t tok = wid; tok < live; tok += kWarps) {
      uint32_t src_row = 0u;
      if constexpr (kTokenSrc == TokenSrc::kDense) {
        src_row = tile * kT + tok;
      } else if (act_aux.grouped_src != 0u) {
        src_row = tile * kT + tok;
      } else {
        const uint32_t p = static_cast<uint32_t>(load_i32_coh(pair_of_slot + tile * kT + tok));
        if (p >= pairs) {
          if (lane == 0u) __trap();
          src_row = 0u;
        } else {
          src_row = p / topk;
        }
      }
      const __half *row_ptr = x + static_cast<size_t>(src_row) * kShapeK + kc * 256u + 8u * lane;
      const uint4 raw = load_v4_coh(reinterpret_cast<const uint4 *>(row_ptr));
      const uint32_t quad0 = 2u * lane;
      const uint32_t ks = quad0 >> 2;
      const uint32_t q_off = quad0 & 3u;
      const uint32_t mt = tok >> 3, t_in_mt = tok & 7u;
      const uint32_t ts = (kT > 8u) ? (t_in_mt ^ (ks & 7u)) : t_in_mt;
      s_x[mt * 512u + ks * 32u + 4u * ts + q_off] = make_uint2(raw.x, raw.y);
      s_x[mt * 512u + ks * 32u + 4u * ts + q_off + 1u] = make_uint2(raw.z, raw.w);
      if (lane == 0u) {
        s_pow2[tok] = load_f32_coh(act_aux.xh_pow2 + static_cast<size_t>(src_row) * kNumChunks + kc);
      }
    }
  } else {
    for (uint32_t tok = wid; tok < live; tok += kWarps) {
    uint32_t src_row = 0u;
    if constexpr (kTokenSrc == TokenSrc::kDense) {
      (void)pair_of_slot;
      (void)pairs;
      (void)topk;
      src_row = tile * kT + tok;
    } else if constexpr (kHasAct) {
      src_row = (pair_of_slot != nullptr) ? (tile * kT + tok) : tile;
    } else {
      if (pair_of_slot != nullptr) {
        const uint32_t p = static_cast<uint32_t>(load_i32_coh(pair_of_slot + tile * kT + tok));
        if (p >= pairs) {
          if (lane == 0u) __trap();
          src_row = 0u;
        } else {
          src_row = p / topk;
        }
      } else {
        src_row = tile / topk;
      }
    }

    const ActT *row_ptr = x + static_cast<size_t>(src_row) * kRowStride + kc * 256u + 8u * lane;
    float v[8];
    if constexpr (kActKind == kMoeActSiluMul) {
      float vg[8], vu[8];
      ActIO<ActT>::load8_coh(vg, row_ptr);
      ActIO<ActT>::load8_coh(vu, row_ptr + kShapeK);
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 8u; i++) v[i] = silu_mul_f32(vg[i], vu[i], clamp_limit);
    } else if constexpr (kActKind == kMoeActClampedRelu2) {
      ActIO<ActT>::load8_coh(v, row_ptr);
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 8u; i++) v[i] = clamped_relu2_f32<ActT>(v[i], clamp_limit);
    } else {
      ActIO<ActT>::load8_coh(v, row_ptr);
    }

    int act_exp_add = 0;
    if constexpr (Trait::kHasActTransform) {
      act_exp_add = Trait::transform_act_256(v, expert, kc, lane, act_aux);
    }

    bool lane_nonfinite = false;
    PRAGMA_UNROLL
    for (uint32_t i = 0u; i < 8u; i++) {
      if (!isfinite(v[i])) lane_nonfinite = true;
    }
    const bool warp_nonfinite = (__any_sync(0xffffffffu, lane_nonfinite) != 0);

    float amax = amax8(v);
    PRAGMA_UNROLL
    for (uint32_t sh = 16u; sh > 0u; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    int e = 0;
    if constexpr (Trait::kHasActTransform) {
      e = warp_nonfinite ? 0 : guard_exponent_bidir<Trait::kMaxActExp>(amax);
    } else {
      e = warp_nonfinite ? 0 : guard_exponent_bidir<kHasAct ? 113 : 112>(amax);
    }

    uint4 h;
    if constexpr (Trait::kActKOrder == KOrder::kQuad0213) {
      const float vo[8] = {v[0], v[2], v[1], v[3], v[4], v[6], v[5], v[7]};
      h = encode8_f16(vo, e);
    } else {
      h = encode8_f16(v, e);
    }
    uint2 q0, q1;
    if constexpr (Trait::kActKOrder == KOrder::kExl3) {
      // Permute 8 half2 pairs per K16 slab by {0, 4, 1, 5, 2, 6, 3, 7} so Mode 0 MMA operand B
      // lane q receives b[0]=(2q, 2q+1), b[1]=(2q+8, 2q+9), matching EXL3 tile permutation.
      const bool odd = (lane & 1u) != 0u;
      const uint32_t x0 = __shfl_xor_sync(0xffffffffu, odd ? h.x : h.z, 1);
      const uint32_t x1 = __shfl_xor_sync(0xffffffffu, odd ? h.y : h.w, 1);
      q0 = odd ? make_uint2(x0, h.z) : make_uint2(h.x, x0);
      q1 = odd ? make_uint2(x1, h.w) : make_uint2(h.y, x1);
    } else {
      q0 = make_uint2(h.x, h.y);
      q1 = make_uint2(h.z, h.w);
    }

    if constexpr (kMode == 0u) {
      const uint32_t quad0 = 2u * lane;
      const uint32_t ks = quad0 >> 2;
      const uint32_t q_off = quad0 & 3u;
      const uint32_t mt = tok >> 3, t_in_mt = tok & 7u;
      const uint32_t ts = (kT > 8u) ? (t_in_mt ^ (ks & 7u)) : t_in_mt;
      s_x[mt * 512u + ks * 32u + 4u * ts + q_off] = q0;
      s_x[mt * 512u + ks * 32u + 4u * ts + q_off + 1u] = q1;
    } else {
      s_x[tok * 64u + 2u * lane] = q0;
      s_x[tok * 64u + 2u * lane + 1u] = q1;
    }

    if constexpr (Trait::kMinGroups > 0u) {
      static_assert(Trait::kMinGroups == 8u || Trait::kMinGroups == 16u);
      int64_t sum_i64 = 0;
      if (!warp_nonfinite) {
        const uint32_t hw[4] = {h.x, h.y, h.z, h.w};
        PRAGMA_UNROLL
        for (uint32_t i = 0u; i < 4u; i++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&hw[i]));
          sum_i64 += static_cast<int64_t>(f.x * 16777216.0f) + static_cast<int64_t>(f.y * 16777216.0f);
        }
      }
      sum_i64 += __shfl_xor_sync(0xffffffffu, sum_i64, 1);
      if constexpr (Trait::kMinGroups == 8u) {
        sum_i64 += __shfl_xor_sync(0xffffffffu, sum_i64, 2);
        if ((lane & 3u) == 0u) {
          s_sum[tok][lane >> 2] = warp_nonfinite ? 0.0f : (static_cast<float>(sum_i64) * 5.9604644775390625e-8f);
        }
      } else {
        if ((lane & 1u) == 0u) {
          s_sum[tok][lane >> 1] = warp_nonfinite ? 0.0f : (static_cast<float>(sum_i64) * 5.9604644775390625e-8f);
        }
      }
    }
    if (lane == 0u) {
      s_pow2[tok] = pow2_f32(warp_nonfinite ? 0 : (e + act_exp_add));
    }
  }
  }
}

// Per-CTA scratch for 256-K partner exponent reduction in compute_exl3_direct_tile (192 B when
// enabled, 1 B placeholder when disabled so non-direct / GGUF kernels pay zero SMEM overhead).
// Hoisted out of compute_exl3_direct_tile so multi-rate EXL3 kernels instantiate it once per CTA.
template <uint32_t kSmemBufs, bool kEnabled>
struct Exl3DirectScratch {
  float dmax[kSmemBufs][8];
  float ndmax[kSmemBufs][8];
  uint32_t dflg[kSmemBufs][8];
};

template <uint32_t kSmemBufs>
struct Exl3DirectScratch<kSmemBufs, false> {
  uint8_t unused;
};

// Direct EXL3 Mode-0 Decode Tile (live == 1, 256-element paired chunks when kPair256=true,
// falling back to 128-element split-K granularity only when kSplitK > kShapeK / 256).
//
// All 8 warps transform up to 8 x 128-element Hadamard blocks (1,024 K) in parallel with
// continuous AHEAD=1 quarter prefetch across 128-block boundaries and zero padded-token SMEM
// zeroing. When kPair256=true, adjacent warps (wid & ~1, wid | 1) share one per-256-K-chunk
// guard exponent and accumulate all 16 consecutive k16 MMAs into one FP32 accumulator before
// folding into y_acc_m0[0], preserving a deterministic 256-element reduction order.

template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    bool kActMul,
    typename ActT,
    typename ActAuxT,
    bool kPair256 = true,
    uint32_t kActKind = kActMul ? kMoeActSiluMul : kMoeActNone>
CUDA_INLINE void compute_exl3_direct_tile(
    const ActT *x,
    const int32_t *__restrict__ wire,
    ActAuxT act_aux,
    uint32_t expert,
    uint32_t tile,
    uint32_t row_tile,
    uint32_t blk_begin,
    uint32_t blk_end,
    uint32_t topk,
    float clamp_limit,
    uint2 (*__restrict__ s_x)[DecodeTileGeom<kTileN, kT, 0u>::kSmemXCount],
    float (*__restrict__ s_pow2)[kT],
    Exl3DirectScratch<DecodeTileGeom<kTileN, kT, 0u>::kSmemBufs, true> &direct_scratch,
    float (&y_acc_m0)[DecodeTileGeom<kTileN, kT, 0u>::kMT][4],
    uint32_t &hi_mask,
    const uint64_t *__restrict__ expert_wire_ptrs = nullptr) {
  static_assert(kTileN == 128u && kT >= 8u, "Direct EXL3 batching requires kTileN == 128 and kT >= 8");
  using Geom = DecodeTileGeom<kTileN, kT, 0u>;
  constexpr uint32_t kRB = kShapeN / 128u;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kSmemBufs = Geom::kSmemBufs;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;
  constexpr uint32_t kBatchBlks = 8u;
  static_assert((kBatchBlks & 1u) == 0u, "kBatchBlks must be even for 256-K pairing");
  constexpr bool kHasAct = (kActKind != kMoeActNone);
  constexpr uint32_t kRowStride = (kActKind == kMoeActSiluMul) ? (2u * kShapeK) : kShapeK;
  constexpr float kHiThresh = 38685626227668133590597632.0f;  // exact 2^+85
  constexpr float kHiDown = 1.0f / 1099511627776.0f;          // exact 2^-40
  constexpr bool kPrefetchQtr = (Trait::kRateX2 <= 8u);
  // Compact power-of-two rates (K1, K2, K4) unroll one full 256-K chunk (4 quarters) to keep
  // AHEAD=1 loads hoisted while staying <= 80 regs on sm_120 and 0 spills on sm_80 and sm_120.
  constexpr bool kUnroll256 =
      kPair256 && ((Trait::kRateX2 & 1u) == 0u) && (Trait::kRateX2 != 6u) && (Trait::kRateX2 <= 8u);

  // Alias caller-owned per-CTA 256-K partner exponent reduction scratch (192 B total).
  auto &s_dmax = direct_scratch.dmax;
  auto &s_ndmax = direct_scratch.ndmax;
  auto &s_dflg = direct_scratch.dflg;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;
  const uint32_t r0 = wid * 16u;

  const uint32_t *expert_wire_base =
      (expert_wire_ptrs != nullptr)
          ? reinterpret_cast<const uint32_t *>(__ldg(expert_wire_ptrs + expert))
          : (reinterpret_cast<const uint32_t *>(wire) +
             static_cast<size_t>(expert * kRB) * kKB * kChunkWords);
  const uint32_t *expert_rb_wire =
      expert_wire_base + static_cast<size_t>(row_tile) * kKB * kChunkWords;
  const uint32_t src_row = kHasAct ? tile : (tile / topk);
  const ActT *x_row = x + static_cast<size_t>(src_row) * kRowStride;
  const size_t su_exp_off = static_cast<size_t>(expert) * act_aux.stride;

  uint32_t sbuf = 0u;
#pragma unroll 1
  for (uint32_t blk_base = blk_begin; blk_base < blk_end;
       blk_base += kBatchBlks, sbuf = (kSmemBufs == 2u) ? (sbuf ^ 1u) : 0u) {
    const uint32_t batch_blks = min(kBatchBlks, blk_end - blk_base);

    // Overlap HBM latency of the first block's wire quarter with parallel 8-warp FWHT128 + barrier.
    // For K3.5 (kRateX2 == 7, 14-word Qtr) under kPair256, defer the initial prefetch until v[4]
    // retires before the second barrier to keep <= 80 regs and 0 spills on sm_120 and sm_80.
    constexpr bool kEarlyQtr = kPrefetchQtr && !(kPair256 && Trait::kRateX2 == 7u);
    typename Trait::Qtr q_cur{};
    if constexpr (kEarlyQtr) {
      q_cur = Trait::load_qtr(
          expert_rb_wire + static_cast<size_t>(blk_base >> 1) * kChunkWords,
          r0, lane, (blk_base & 1u) << 1);
    }

    if constexpr (kPair256) {
      float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      bool pre_down = false;
      if (wid < batch_blks) {
        const uint32_t blk = blk_base + wid;
        const uint32_t col = blk * 128u + 4u * lane;
        if constexpr (kActKind == kMoeActSiluMul) {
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
        const half *su_ptr = (act_aux.su != nullptr) ? (act_aux.su + su_exp_off + col) : nullptr;
        pre_down = exl3_apply_su_fwht128_4x32(v, su_ptr, lane);

        bool lane_nf = false;
        float amax = 0.0f;
        PRAGMA_UNROLL
        for (uint32_t i = 0u; i < 4u; i++) {
          if (!isfinite(v[i])) lane_nf = true;
          amax = fmaxf(amax, fabsf(v[i]));
        }
        const bool warp_nf = (__any_sync(0xffffffffu, lane_nf) != 0);
        PRAGMA_UNROLL
        for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
        }
        if (lane == 0u) {
          s_dmax[sbuf][wid] = pre_down ? amax : 0.0f;
          s_ndmax[sbuf][wid] = pre_down ? 0.0f : amax;
          s_dflg[sbuf][wid] = (warp_nf ? 1u : 0u) | (pre_down ? 2u : 0u);
        }
      }
      __syncthreads();

      if (wid < batch_blks) {
        const uint32_t partner = wid ^ 1u;
        const float ch_amax_down = fmaxf(s_dmax[sbuf][wid], s_dmax[sbuf][partner]);
        const float ch_amax_nodown = fmaxf(s_ndmax[sbuf][wid], s_ndmax[sbuf][partner]);
        const uint32_t ch_flags = s_dflg[sbuf][wid] | s_dflg[sbuf][partner];
        const bool ch_nf = ((ch_flags & 1u) != 0u);
        const bool ch_any_down = (!ch_nf) && ((ch_flags & 2u) != 0u);
        const float eff_amax =
            ch_any_down ? fmaxf(ch_amax_down, ch_amax_nodown * 9.765625e-4f) : ch_amax_nodown;
        const int e = ch_nf ? 0 : guard_exponent_bidir<Trait::kMaxActExp>(eff_amax);
        const int e_total = ch_nf ? 0 : (e + (ch_any_down ? 10 : 0));
        const float down_main = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
        const float down_nodown = __uint_as_float(static_cast<uint32_t>(127 - e_total) << 23);
        const bool use_nodown = ch_any_down && !pre_down;
        const float d_blk = use_nodown ? down_nodown : down_main;
        s_x[sbuf][wid * 32u + lane] =
            exl3_encode_perm4_f16(v, d_blk, (!ch_nf && (e != 0 || use_nodown)), lane);
        if ((wid & 1u) == 0u && lane == 0u) {
          s_pow2[sbuf][wid >> 1] = pow2_f32(e_total);
        }
      }
      if constexpr (kPrefetchQtr && !kEarlyQtr) {
        q_cur = Trait::load_qtr(
            expert_rb_wire + static_cast<size_t>(blk_base >> 1) * kChunkWords,
            r0, lane, (blk_base & 1u) << 1);
      }
      __syncthreads();
    } else {
      if (wid < batch_blks) {
        const uint32_t blk = blk_base + wid;
        const uint32_t col = blk * 128u + 4u * lane;
        float v[4];
        if constexpr (kActKind == kMoeActSiluMul) {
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
        const half *su_ptr = (act_aux.su != nullptr) ? (act_aux.su + su_exp_off + col) : nullptr;
        const bool pre_down = exl3_apply_su_fwht128_4x32(v, su_ptr, lane);

        bool lane_nf = false;
        float amax = 0.0f;
        PRAGMA_UNROLL
        for (uint32_t i = 0u; i < 4u; i++) {
          if (!isfinite(v[i])) lane_nf = true;
          amax = fmaxf(amax, fabsf(v[i]));
        }
        const bool warp_nf = (__any_sync(0xffffffffu, lane_nf) != 0);
        PRAGMA_UNROLL
        for (uint32_t sh = 16u; sh > 0u; sh >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
        }
        const int e = warp_nf ? 0 : guard_exponent_bidir<Trait::kMaxActExp>(amax);
        const float d_blk = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
        s_x[sbuf][wid * 32u + lane] = exl3_encode_perm4_f16(v, d_blk, (!warp_nf && e != 0), lane);
        if (lane == 0u) {
          s_pow2[sbuf][wid] = pow2_f32(warp_nf ? 0 : (e + (pre_down ? 10 : 0)));
        }
      }
      __syncthreads();
    }

    auto fold_acc = [&](float p0, float p2, float pw_in) {
      float pw_s = pw_in;
      if ((hi_mask & 1u) == 0u && pw_s > kHiThresh) {
        y_acc_m0[0][0] *= kHiDown;
        y_acc_m0[0][2] *= kHiDown;
        hi_mask |= 1u;
      }
      if ((hi_mask & 1u) != 0u) pw_s *= kHiDown;
      y_acc_m0[0][0] = fmaf(p0, pw_s, y_acc_m0[0][0]);
      y_acc_m0[0][2] = fmaf(p2, pw_s, y_acc_m0[0][2]);
    };

    if constexpr (kUnroll256) {
      static_assert(kPrefetchQtr, "kUnroll256 implies kPrefetchQtr");
      const uint32_t batch_chunks = batch_blks >> 1;
#pragma unroll 1
      for (uint32_t c_idx = 0u; c_idx < batch_chunks; c_idx++) {
        const uint32_t kc_cur = (blk_base >> 1) + c_idx;
        const uint32_t *chunk_cur = expert_rb_wire + static_cast<size_t>(kc_cur) * kChunkWords;
        const float pw = (q == 0u) ? s_pow2[sbuf][c_idx] : 0.0f;
        float p_chk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto mma_tok0 = [&](const uint32_t (&a_reg)[4], uint32_t s_in_256) {
          const uint2 xv =
              (g == 0u) ? s_x[sbuf][c_idx * 64u + s_in_256 * 4u + q] : make_uint2(0u, 0u);
          const uint32_t b[2] = {xv.x, xv.y};
          mma_m16n8k16_f32_f16(a_reg, b, p_chk);
        };
        uint32_t a[4];
        typename Trait::Qtr q_nxt{};

        PRAGMA_UNROLL
        for (uint32_t qk = 0u; qk < 4u; qk++) {
          if (qk < 3u) {
            q_nxt = Trait::load_qtr(chunk_cur, r0, lane, qk + 1u);
          } else if (c_idx + 1u < batch_chunks) {
            q_nxt = Trait::load_qtr(chunk_cur + kChunkWords, r0, lane, 0u);
          }
          Trait::template decode_k16_f16_static<0u>(q_cur, lane, a);
          mma_tok0(a, qk * 4u + 0u);
          Trait::template decode_k16_f16_static<1u>(q_cur, lane, a);
          mma_tok0(a, qk * 4u + 1u);
          Trait::template decode_k16_f16_static<2u>(q_cur, lane, a);
          mma_tok0(a, qk * 4u + 2u);
          Trait::template decode_k16_f16_static<3u>(q_cur, lane, a);
          mma_tok0(a, qk * 4u + 3u);
          if (qk < 3u || c_idx + 1u < batch_chunks) q_cur = q_nxt;
        }
        if (q == 0u) fold_acc(p_chk[0], p_chk[2], pw);
      }
    } else {
      float p_blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (uint32_t b_idx = 0u; b_idx < batch_blks; b_idx++) {
        const uint32_t blk = blk_base + b_idx;
        const uint32_t kc_cur = blk >> 1;
        const uint32_t qk0 = (blk & 1u) << 1;
        const uint32_t *chunk_cur = expert_rb_wire + static_cast<size_t>(kc_cur) * kChunkWords;
        typename Trait::Qtr q_nxt{};
        if constexpr (kPrefetchQtr) {
          q_nxt = Trait::load_qtr(chunk_cur, r0, lane, qk0 + 1u);
        } else {
          q_cur = Trait::load_qtr(chunk_cur, r0, lane, qk0);
        }

        if constexpr (!kPair256) {
          p_blk[0] = 0.0f;
          p_blk[1] = 0.0f;
          p_blk[2] = 0.0f;
          p_blk[3] = 0.0f;
        }
        auto mma_tok0 = [&](const uint32_t (&a)[4], uint32_t s_in_128) {
          const uint2 xv =
              (g == 0u) ? s_x[sbuf][b_idx * 32u + s_in_128 * 4u + q] : make_uint2(0u, 0u);
          const uint32_t b[2] = {xv.x, xv.y};
          mma_m16n8k16_f32_f16(a, b, p_blk);
        };

        uint32_t a[4];
        Trait::template decode_k16_f16_static<0u>(q_cur, lane, a);
        mma_tok0(a, 0u);
        Trait::template decode_k16_f16_static<1u>(q_cur, lane, a);
        mma_tok0(a, 1u);
        Trait::template decode_k16_f16_static<2u>(q_cur, lane, a);
        mma_tok0(a, 2u);
        Trait::template decode_k16_f16_static<3u>(q_cur, lane, a);
        mma_tok0(a, 3u);

        if constexpr (kPrefetchQtr) {
          q_cur = q_nxt;
          if (b_idx + 1u < batch_blks) {
            const uint32_t nblk = blk + 1u;
            const uint32_t *chunk_nxt =
                expert_rb_wire + static_cast<size_t>(nblk >> 1) * kChunkWords;
            q_nxt = Trait::load_qtr(chunk_nxt, r0, lane, (nblk & 1u) << 1);
          }
        } else {
          q_cur = Trait::load_qtr(chunk_cur, r0, lane, qk0 + 1u);
        }

        Trait::template decode_k16_f16_static<0u>(q_cur, lane, a);
        mma_tok0(a, 4u);
        Trait::template decode_k16_f16_static<1u>(q_cur, lane, a);
        mma_tok0(a, 5u);
        Trait::template decode_k16_f16_static<2u>(q_cur, lane, a);
        mma_tok0(a, 6u);
        Trait::template decode_k16_f16_static<3u>(q_cur, lane, a);
        mma_tok0(a, 7u);

        if constexpr (kPrefetchQtr) {
          if (b_idx + 1u < batch_blks) q_cur = q_nxt;
        }

        if constexpr (kPair256) {
          if ((b_idx & 1u) == 1u) {
            if (q == 0u) fold_acc(p_blk[0], p_blk[2], s_pow2[sbuf][b_idx >> 1]);
            p_blk[0] = 0.0f;
            p_blk[1] = 0.0f;
            p_blk[2] = 0.0f;
            p_blk[3] = 0.0f;
          }
        } else {
          if (q == 0u) fold_acc(p_blk[0], p_blk[2], s_pow2[sbuf][b_idx]);
        }
      }
    }
    if constexpr (kSmemBufs == 1u) {
      if (blk_base + kBatchBlks < blk_end) __syncthreads();
    }
  }
}

// Shared K-chunk decode & MMA loop for one (expert, tile, row_tile, [kc_begin, kc_end)) unit.
// Caller owns table staging (table_ptr/copy_off already prepared) and epilogue / split-K reduction.
// Guaranteed ZERO early returns so callers never skip CTA barriers.
template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kMode,
    uint32_t kCopies,
    bool kActMul,
    typename ActT = __nv_bfloat16,
    typename ActAuxT = const void *,
    bool kPreHad = false,
    TokenSrc kTokenSrc = TokenSrc::kMoERouted,
    uint32_t kActKind = kActMul ? kMoeActSiluMul : kMoeActNone,
    bool kSingleTok = false>
CUDA_INLINE void compute_decode_tile(
    const typename SelectDecodeInAct<kPreHad, ActT>::type *x,
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const uint8_t *table_ptr,
    uint32_t copy_off,
    ActAuxT act_aux,
    const int32_t *pair_of_slot,
    uint32_t expert,
    uint32_t tile,
    uint32_t live,
    uint32_t row_tile,
    uint32_t kc_begin,
    uint32_t kc_end,
    uint32_t m,
    uint32_t topk,
    float clamp_limit,
    uint2 (*__restrict__ s_x)[DecodeTileGeom<kTileN, kT, kMode>::kSmemXCount],
    float (*__restrict__ s_sum)[kT][(Trait::kMinGroups > 0u) ? Trait::kMinGroups : 1u],
    float (*__restrict__ s_pow2)[kT],
    float (&y_acc_m0)[DecodeTileGeom<kTileN, kT, kMode>::kMT][4],
    float (&y_acc_m2)[4],
    uint32_t *hi_mask = nullptr,
    const uint64_t *__restrict__ expert_wire_ptrs = nullptr) {
  static_assert(kMode == 0u || Trait::kSupportsMode2, "FormatTrait does not support Mode 2");
  using Geom = DecodeTileGeom<kTileN, kT, kMode>;
  constexpr uint32_t kRB = kShapeN / 128u;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kWarps = Geom::kWarps;
  constexpr uint32_t kMT = Geom::kMT;
  static_assert(!kSingleTok || kMT == 1u, "kSingleTok requires kMT == 1");
  constexpr uint32_t kSmemBufs = Geom::kSmemBufs;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;

  const uint32_t global_row_base = row_tile * kTileN;
  const uint32_t r_in_128_cta = global_row_base & 127u;
  const uint32_t rb_w =
      (kTileN <= 128u) ? (global_row_base >> 7)
                       : ((global_row_base + wid * ((kMode == 2u) ? 32u : 16u)) >> 7);
  const uint32_t r0 = (kTileN <= 128u) ? (r_in_128_cta + wid * 16u) : ((global_row_base + wid * 16u) & 127u);
  const uint32_t rl =
      (kTileN <= 128u) ? (r_in_128_cta + wid * 32u + lane) : (((global_row_base + wid * 32u) & 127u) + lane);

  const uint32_t *expert_wire_base =
      (expert_wire_ptrs != nullptr)
          ? reinterpret_cast<const uint32_t *>(__ldg(expert_wire_ptrs + expert))
          : (reinterpret_cast<const uint32_t *>(wire) +
             static_cast<size_t>(expert * kRB) * kKB * kChunkWords);
  const uint32_t *expert_rb_wire =
      expert_wire_base + static_cast<size_t>(rb_w) * kKB * kChunkWords;
  const half *expert_rb_dscale =
      Trait::kHasDscale ? (dscale + static_cast<size_t>((expert * kRB + rb_w) * kKB) * 128u) : nullptr;

  if constexpr (!kPreHad && !kSingleTok) {
    // kPreHad and kSingleTok predicate inactive lanes directly in MMA, avoiding padded SMEM zeroing.
    if (live < kT) {
      zero_padded_p1_smem<Trait, kT, kMode, kWarps, kSmemBufs>(live, s_x, s_sum, s_pow2);
    }
  }

  uint32_t sbuf = 0u;
#pragma unroll 1
  for (uint32_t kc = kc_begin; kc < kc_end; kc++, sbuf = (kSmemBufs == 2u) ? (sbuf ^ 1u) : 0u) {
    const uint32_t *chunk_ptr = expert_rb_wire + static_cast<size_t>(kc) * kChunkWords;
    const half *d_ptr = Trait::kHasDscale ? (expert_rb_dscale + static_cast<size_t>(kc) * 128u) : nullptr;

    typename Trait::HdrM0 hdr{};
    typename Trait::HdrM2 hdr_m2{};
    if constexpr (kMode == 0u) {
      hdr = Trait::hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
    } else {
      hdr_m2 = Trait::hoist_hdr_m2(chunk_ptr, d_ptr, rl, lane);
    }
    prepare_p1_chunk<Trait, kShapeK, kT, kMode, kWarps, kActMul, ActT, ActAuxT, kPreHad, kTokenSrc, kActKind>(
        x, act_aux, pair_of_slot, expert, tile, live, m, topk, kc, clamp_limit,
        s_x[sbuf], s_sum[sbuf], s_pow2[sbuf]);
    __syncthreads();

    if constexpr (kMode == 0u) {
      auto mma_m0 = [&](const uint32_t (&a)[4], uint32_t ks, float (&acc)[kMT][4]) {
        const uint32_t swiz_lane = (kMT > 1u) ? (lane ^ ((ks & 7u) << 2)) : lane;
        PRAGMA_UNROLL
        for (uint32_t mt = 0u; mt < kMT; mt++) {
          uint2 xv = make_uint2(0u, 0u);
          if constexpr (kSingleTok) {
            if (g == 0u) {
              xv = s_x[sbuf][ks * 32u + lane];
            }
          } else if constexpr (kPreHad) {
            if (8u * mt + g < live) {
              xv = s_x[sbuf][mt * 512u + ks * 32u + swiz_lane];
            }
          } else {
            xv = s_x[sbuf][mt * 512u + ks * 32u + swiz_lane];
          }
          const uint32_t b[2] = {xv.x, xv.y};
          mma_m16n8k16_f32_f16(a, b, acc[mt]);
        }
      };
      if constexpr (Trait::kHasOutTransform) {
        Trait::template accumulate_m0<kCopies, kT>(
            chunk_ptr, d_ptr, table_ptr, copy_off, r0, lane, live,
            hdr, s_sum[sbuf], s_pow2[sbuf], mma_m0, y_acc_m0, *hi_mask);
      } else {
        (void)hi_mask;
        Trait::template accumulate_m0<kCopies, kT>(
            chunk_ptr, d_ptr, table_ptr, copy_off, r0, lane, live,
            hdr, s_sum[sbuf], s_pow2[sbuf], mma_m0, y_acc_m0);
      }
      if constexpr (kSmemBufs == 1u) {
        if (kc + 1u < kc_end) __syncthreads();
      }
    } else {
      (void)hi_mask;
      const bool diag_active = kSingleTok ? (((g >> 1) == q) && ((g & 1u) == 0u)) : ((g >> 1) == q);
      const uint32_t diag_tok = kSingleTok ? 0u : (g & 1u);
      auto mma_m2 = [&](uint32_t a0, uint32_t a2, uint32_t kq, float (&acc)[4]) {
        const uint32_t a[4] = {a0, 0u, a2, 0u};
        const uint2 xv = diag_active ? s_x[sbuf][diag_tok * 64u + kq] : make_uint2(0u, 0u);
        const uint32_t b[2] = {xv.x, xv.y};
        mma_m16n8k16_f32_f16(a, b, acc);
      };
      Trait::template accumulate_m2<kCopies, kT>(
          chunk_ptr, d_ptr, table_ptr, copy_off, rl, lane, live,
          hdr_m2, s_sum[sbuf], s_pow2[sbuf], mma_m2, y_acc_m2);
    }
  }
}

}  // namespace sm120_unified
