#pragma once

// Unified Format-Agnostic SM75..SM121 P1 / Option-B MoE Decode Engine (parameterized on FormatTrait).
//
// ZERO format-name conditionals exist anywhere in this file; parameterized solely on FormatTrait
// properties. Shares activation prep and decode/MMA tile computation via decode_tile.cuh:
//   - Mode 0: Ordinary Transposed MMA (16 rows/warp, kT in {8,16,32,64}, 100% coalesced 128B loads)
//   - Mode 2: Diagonal Transposed MMA (1 whole wire row/lane = 32 rows/warp, kT=2)
//   - Direct mode (0 route launch, M <= direct_max_m) AND Compact Grouped mode (M = 2..64+)
//   - Fused SiLU(gate)*up prologue (kActMul=true) with optional SwiGLU clamp
//   - Exact int64 group-sum reduction for affine-min formats (kMinGroups in {0, 8, 16})
//   - CTA-level full-FP32 deterministic split-K (1 GPU-scope atomic/CTA, zero-at-rest)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"
#include "decode_tile.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

// Zero an output tile for a token that routes zero experts to this EP shard (kFuseFinalize only).
template <uint32_t kShapeN, uint32_t kTileN, uint32_t kWarps, typename ActT>
CUDA_INLINE void p1_moe_zero_if_no_local_expert(
    const int32_t *topk_ids,
    ActT *__restrict__ out,
    uint32_t tok,
    uint32_t row_tile,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local) {
  uint32_t local_cnt = 0u;
  for (uint32_t k = 0u; k < topk; k++) {
    uint32_t ek = 0u;
    if (decode_local_expert(load_i32_coh(topk_ids + tok * topk + k), e_off, e_local, ek)) {
      local_cnt++;
    }
  }
  if (local_cnt == 0u) {
    const uint32_t global_row_base = row_tile * kTileN;
    for (uint32_t r = threadIdx.x; r < kTileN; r += kWarps * 32u) {
      out[static_cast<size_t>(tok) * kShapeN + global_row_base + r] = ActIO<ActT>::from_f32_rn(0.0f);
    }
  }
}

// Shared EXL3 Mode-0 decode epilogue (H_128 + sv + deferred-scale split-K harmonization).
// Parameterized on (sv_expert, sv_row_base) so uniform kernels pass (expert, global_row_base)
// while multi-rate w13 kernels pass virtual-expert (v_expert, local_row_tile * 128) and still
// address y / split_partials / split_counters by global (row_tile, global_row_base).
template <
    uint32_t kShapeN,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kSplitK,
    bool kFuseFinalize,
    typename ActT,
    typename OutAuxT>
CUDA_INLINE bool p1_exl3_decode_epilogue(
    ActT *y,
    float *split_partials,
    uint32_t *split_counters,
    OutAuxT out_aux,
    uint2 (*__restrict__ s_x)[DecodeTileGeom<kTileN, kT, 0u>::kSmemXCount],
    uint8_t (&s_epi_hi)[8],
    uint32_t &s_splitk_last,
    const float (&y_acc_m0)[DecodeTileGeom<kTileN, kT, 0u>::kMT][4],
    uint32_t hi_mask,
    uint32_t sv_expert,
    uint32_t sv_row_base,
    uint32_t row_tile,
    uint32_t global_row_base,
    uint32_t split_idx,
    uint32_t tile,
    uint32_t live,
    uint32_t slot_base,
    uint32_t max_slots,
    uint32_t eff_y_stride) {
  using Geom = DecodeTileGeom<kTileN, kT, 0u>;
  constexpr uint32_t kRB = kShapeN / 128u;
  constexpr uint32_t kWarps = Geom::kWarps;
  constexpr uint32_t kMT = Geom::kMT;
  constexpr uint32_t kSmemXBytes = Geom::kSmemBufs * Geom::kSmemXCount * sizeof(uint2);
  static_assert(kWarps == 8u && kTileN == 128u);

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;

  constexpr float kHiUp = 1099511627776.0f;          // exact 2^+40
  constexpr float kHiDown = 1.0f / 1099511627776.0f;  // exact 2^-40
  float sv_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  if (out_aux.sv != nullptr) {
    const half *sv_ptr =
        out_aux.sv + static_cast<size_t>(sv_expert) * out_aux.stride + sv_row_base + 4u * lane;
    const uint2 sv_raw = load_v2_coh(reinterpret_cast<const uint2 *>(sv_ptr));
    const float2 sv01 = __half22float2(*reinterpret_cast<const __half2 *>(&sv_raw.x));
    const float2 sv23 = __half22float2(*reinterpret_cast<const __half2 *>(&sv_raw.y));
    sv_v[0] = sv01.x;
    sv_v[1] = sv01.y;
    sv_v[2] = sv23.x;
    sv_v[3] = sv23.y;
  }

  constexpr uint32_t kEpiTok = 8u;
  constexpr uint32_t kOutStride = 132u;
  static_assert(kEpiTok * kOutStride * sizeof(float) <= kSmemXBytes,
                "s_out[8][132] must fit inside dead s_x");
  float *s_out = reinterpret_cast<float *>(s_x);
  const uint32_t r_cta0 = wid * 16u + g;
  const uint32_t r_cta1 = r_cta0 + 8u;

  if constexpr (kSplitK == 1u) {
    (void)split_partials;
    (void)split_counters;
    (void)s_splitk_last;
    (void)row_tile;
    (void)split_idx;
    (void)tile;
    (void)max_slots;
    __syncthreads();  // Barrier 1: all s_x reads from K-loop complete before aliasing
    PRAGMA_UNROLL
    for (uint32_t mt = 0u; mt < kMT; mt++) {
      const uint32_t base_tok = 8u * mt;
      const bool chunk_active = (base_tok < live);
      const uint32_t chunk_live = chunk_active ? min(kEpiTok, live - base_tok) : 0u;
      if (chunk_active) {
        const uint32_t lt0 = 2u * q, lt1 = lt0 + 1u;
        if (lt0 < chunk_live) {
          s_out[lt0 * kOutStride + r_cta0] = y_acc_m0[mt][0];
          s_out[lt0 * kOutStride + r_cta1] = y_acc_m0[mt][2];
        }
        if (lt1 < chunk_live) {
          s_out[lt1 * kOutStride + r_cta0] = y_acc_m0[mt][1];
          s_out[lt1 * kOutStride + r_cta1] = y_acc_m0[mt][3];
        }
        if (wid == 0u && g == 0u) {
          if (lt0 < chunk_live) s_epi_hi[lt0] = ((hi_mask >> (2u * mt)) & 1u) ? 1u : 0u;
          if (lt1 < chunk_live) s_epi_hi[lt1] = ((hi_mask >> (2u * mt + 1u)) & 1u) ? 1u : 0u;
        }
      }
      __syncthreads();  // Barrier 2: publish s_out & s_epi_hi writes before warps 0..7 read 1 token each
      if (wid < chunk_live) {
        const float4 f4 = *reinterpret_cast<const float4 *>(s_out + wid * kOutStride + 4u * lane);
        float ov[4] = {f4.x, f4.y, f4.z, f4.w};
        const float extra_pow2 = (s_epi_hi[wid] != 0u) ? kHiUp : 1.0f;
        if (out_aux.sv != nullptr) {
          fwht128_4x32_apply_sv(ov, lane, sv_v, extra_pow2);
        } else if (extra_pow2 != 1.0f) {
          ov[0] *= extra_pow2;
          ov[1] *= extra_pow2;
          ov[2] *= extra_pow2;
          ov[3] *= extra_pow2;
        }
        ActT *dst = y + static_cast<size_t>(slot_base + base_tok + wid) * eff_y_stride +
                    global_row_base + 4u * lane;
        ActIO<ActT>::template store4<kFuseFinalize>(dst, ov);
      }
      if constexpr (kMT > 1u) {
        if (mt + 1u < kMT) __syncthreads();  // Barrier 3: finish s_out reads before next chunk
      }
    }
    return true;
  }

  // kSplitK > 1: scatter through dead s_x -> coalesced 128-bit store_f32x4_cg partials +
  // per-(split, slot, row_tile) deferred scale tail, then last CTA harmonizes scales in
  // ascending split order via ld.global.cg and applies fwht128_4x32_apply_sv in registers.
  const size_t slot_stride = static_cast<size_t>(max_slots) * kShapeN;
  const size_t scale_base = static_cast<size_t>(kSplitK) * slot_stride;
  const size_t split_off = static_cast<size_t>(split_idx) * slot_stride;

  __syncthreads();  // Barrier 1: all s_x reads complete before aliasing s_x as s_out
  PRAGMA_UNROLL
  for (uint32_t mt = 0u; mt < kMT; mt++) {
    const uint32_t base_tok = 8u * mt;
    const bool chunk_active = (base_tok < live);
    const uint32_t chunk_live = chunk_active ? min(kEpiTok, live - base_tok) : 0u;
    if (chunk_active) {
      const uint32_t lt0 = 2u * q, lt1 = lt0 + 1u;
      if (lt0 < chunk_live) {
        s_out[lt0 * kOutStride + r_cta0] = y_acc_m0[mt][0];
        s_out[lt0 * kOutStride + r_cta1] = y_acc_m0[mt][2];
      }
      if (lt1 < chunk_live) {
        s_out[lt1 * kOutStride + r_cta0] = y_acc_m0[mt][1];
        s_out[lt1 * kOutStride + r_cta1] = y_acc_m0[mt][3];
      }
      if (wid == 0u && g == 0u) {
        if (lt0 < chunk_live) s_epi_hi[lt0] = ((hi_mask >> (2u * mt)) & 1u) ? 1u : 0u;
        if (lt1 < chunk_live) s_epi_hi[lt1] = ((hi_mask >> (2u * mt + 1u)) & 1u) ? 1u : 0u;
      }
    }
    __syncthreads();  // Barrier 2: publish s_out & s_epi_hi before warps 0..7 store 128-bit float4
    if (wid < chunk_live) {
      const float4 f4 = *reinterpret_cast<const float4 *>(s_out + wid * kOutStride + 4u * lane);
      const size_t sl = static_cast<size_t>(slot_base + base_tok + wid);
      store_f32x4_cg(
          split_partials + split_off + sl * kShapeN + global_row_base + 4u * lane, f4);
      if (lane == 0u) {
        const float sc = (s_epi_hi[wid] != 0u) ? kHiUp : 1.0f;
        store_f32_cg(
            split_partials + scale_base + (sl * kRB + row_tile) * kSplitK + split_idx,
            sc);
      }
    }
    if constexpr (kMT > 1u) {
      if (mt + 1u < kMT) __syncthreads();
    }
  }
  const bool is_final_tile =
      splitk_cta_arrive_is_last<kSplitK>(split_counters, tile, row_tile, gridDim.x, s_splitk_last);
  if (is_final_tile) {
    PRAGMA_UNROLL
    for (uint32_t mt = 0u; mt < kMT; mt++) {
      const uint32_t tok = 8u * mt + wid;
      if (tok < live) {
        const size_t sl = static_cast<size_t>(slot_base + tok);
        const size_t row_off = sl * kShapeN + global_row_base + 4u * lane;
        // Coalesced single-sector load of all kSplitK scales across lanes 0..kSplitK-1.
        const float sc_lane =
            (lane < kSplitK)
                ? load_f32_cg(split_partials + scale_base + (sl * kRB + row_tile) * kSplitK + lane)
                : 1.0f;
        const uint32_t hi_bits = __ballot_sync(0xffffffffu, sc_lane > 1.0f);
        const bool any_hi = (hi_bits != 0u);
        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        PRAGMA_UNROLL
        for (uint32_t s = 0u; s < kSplitK; s++) {
          const float4 p4 = load_f32x4_cg(
              split_partials + static_cast<size_t>(s) * slot_stride + row_off);
          if (any_hi && ((hi_bits & (1u << s)) == 0u)) {
            ov[0] = fmaf(p4.x, kHiDown, ov[0]);
            ov[1] = fmaf(p4.y, kHiDown, ov[1]);
            ov[2] = fmaf(p4.z, kHiDown, ov[2]);
            ov[3] = fmaf(p4.w, kHiDown, ov[3]);
          } else {
            ov[0] += p4.x;
            ov[1] += p4.y;
            ov[2] += p4.z;
            ov[3] += p4.w;
          }
        }
        const float extra_pow2 = any_hi ? kHiUp : 1.0f;
        if (out_aux.sv != nullptr) {
          fwht128_4x32_apply_sv(ov, lane, sv_v, extra_pow2);
        } else if (extra_pow2 != 1.0f) {
          ov[0] *= extra_pow2;
          ov[1] *= extra_pow2;
          ov[2] *= extra_pow2;
          ov[3] *= extra_pow2;
        }
        const size_t y_off = sl * eff_y_stride + global_row_base + 4u * lane;
        ActIO<ActT>::template store4<kFuseFinalize>(y + y_off, ov);
      }
    }
  }
  return is_final_tile;
}

// Option B: direct w2 + deterministic ascending top-k finalize epilogue via zero-at-rest rb_done.
// Warp 0 counts local experts in parallel (1 L2 roundtrip) and the last CTA accumulates kTileN
// output columns across its threads via ld.global.cg in ascending k order.
template <uint32_t kShapeN, uint32_t kTileN, uint32_t kWarps, typename ActT>
CUDA_INLINE void p1_moe_fuse_finalize_epilogue(
    const ActT *y,
    const int32_t *topk_ids,
    const float *topk_weights,
    uint32_t *rb_done,
    ActT *__restrict__ out,
    uint32_t &s_fin_last,
    uint32_t tile,
    uint32_t row_tile,
    uint32_t global_row_base,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  __syncthreads();
  const uint32_t tok = tile / topk;
  if (wid == 0u) {
    uint32_t local_cnt = 0u;
    for (uint32_t k0 = 0u; k0 < topk; k0 += 32u) {
      bool is_loc = false;
      if (k0 + lane < topk) {
        uint32_t ek = 0u;
        is_loc = decode_local_expert(load_i32_coh(topk_ids + tok * topk + k0 + lane), e_off, e_local, ek);
      }
      local_cnt += __popc(__ballot_sync(0xffffffffu, is_loc));
    }
    if (lane == 0u) {
      uint32_t *rb_ptr = rb_done + 16u * (tok * gridDim.x + row_tile);
      const uint32_t prev = atom_add_acq_rel_gpu_u32(rb_ptr, 1u);
      const bool last = (prev + 1u == local_cnt);
      if (last) {
        st_relaxed_gpu_u32(rb_ptr, 0u);
      }
      s_fin_last = last ? 1u : 0u;
    }
  }
  __syncthreads();
  if (s_fin_last != 0u) {
    for (uint32_t r = threadIdx.x; r < kTileN; r += kWarps * 32u) {
      const uint32_t col = global_row_base + r;
      float acc = 0.0f;
      for (uint32_t k = 0u; k < topk; k++) {
        const uint32_t p = tok * topk + k;
        uint32_t ek = 0u;
        if (decode_local_expert(load_i32_coh(topk_ids + p), e_off, e_local, ek)) {
          const float yv = ActIO<ActT>::to_f32(
              ActIO<ActT>::load_cg(y + static_cast<size_t>(p) * kShapeN + col));
          acc = fmaf(load_f32_coh(topk_weights + p), yv, acc);
        }
      }
      out[static_cast<size_t>(tok) * kShapeN + col] = ActIO<ActT>::from_f32_rn(acc);
    }
  }
}

template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kMode,
    uint32_t kSplitK,
    uint32_t kCopies,
    bool kActMul,
    bool kDirect,
    bool kFuseFinalize = false,
    typename ActT = __nv_bfloat16,
    typename ActAuxT = const void *,
    typename OutAuxT = const void *,
    bool kPreHad = false,
    uint32_t kActKind = kActMul ? kMoeActSiluMul : kMoeActNone>
__global__ void __launch_bounds__(
    DecodeTileGeom<kTileN, kT, kMode>::kWarps * 32u,
    (DecodeTileGeom<kTileN, kT, kMode>::kWarps <= 4u)
        ? 4
        : ((kMode == 0u && kT >= 32u)
               ? 1
               : ((kMode == 0u && kT == 8u && Trait::kOutHasHadamard && Trait::kWords <= 32u) ? 3 : 2)))
p1_moe_decode_kernel(
    const typename SelectDecodeInAct<kPreHad, ActT>::type *x,
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const void *__restrict__ g_table,
    ActAuxT act_aux,
    OutAuxT out_aux,
    const int32_t *topk_ids,
    const int32_t *meta,
    ActT *y,
    float *split_partials,
    uint32_t *split_counters,
    const float *topk_weights,
    uint32_t *rb_done,
    ActT *__restrict__ out,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles,
    float clamp_limit,
    const int32_t *expert_remap,
    uint32_t remap_len,
    uint32_t y_stride,
    const uint64_t *__restrict__ expert_wire_ptrs) {
  static_assert(kShapeN % 128u == 0u && kShapeK % 256u == 0u);
  constexpr bool kDirectExl3 =
      (kMode == 0u && kDirect && !kPreHad &&
       Trait::kHasActTransform && Trait::kActKOrder == KOrder::kExl3);
  static_assert(kSplitK >= 1u && kSplitK <= (kDirectExl3 ? (kShapeK / 128u) : (kShapeK / 256u)));
  static_assert(kTileN == 32u || kTileN == 64u || kTileN == 128u || (kMode == 0u && kTileN == 256u));
  static_assert((kMode == 0u && (kT == 8u || kT == 16u || kT == 32u || kT == 64u)) ||
                (kMode == 2u && kT == 2u));
  static_assert(kMode == 0u || Trait::kSupportsMode2, "FormatTrait does not support Mode 2");
  static_assert(Trait::kWords == 4u * Trait::kUnits + Trait::kTail);
  constexpr bool kHasAct = (kActKind != kMoeActNone);
  static_assert(!kFuseFinalize || (kDirect && kHasAct),
                "kFuseFinalize requires direct w2 (kDirect && kHasAct)");
  static_assert(!kPreHad || (!kDirect && !kHasAct && kMode == 0u && Trait::kActKOrder == KOrder::kExl3),
                "kPreHad requires grouped Mode 0 EXL3 with kActKind=kMoeActNone");
  static_assert(!Trait::kHasOutTransform || (kTileN % 128u == 0u),
                "EXL3 128-wide output Hadamard requires kTileN % 128 == 0");
  static_assert(!Trait::kOutHasHadamard || (kMode == 0u && kTileN == 128u),
                "128-wide output Hadamard requires Mode 0 and kTileN == 128");
  static_assert(!Trait::kOutHasHadamard || kSplitK <= 32u,
                "EXL3 split-K warp-ballot deferred-scale mask supports kSplitK <= 32");
  static_assert(!Trait::kHasActTransform || !IsPtr<ActAuxT>::value,
                "Transform-enabled traits must pass ActAuxT by value");
  static_assert(!Trait::kOutHasHadamard || !IsPtr<OutAuxT>::value,
                "Hadamard-output traits must pass OutAuxT by value");

  using Geom = DecodeTileGeom<kTileN, kT, kMode>;
  constexpr uint32_t kRB = kShapeN / 128u;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kWarps = Geom::kWarps;
  constexpr uint32_t kMT = Geom::kMT;
  constexpr uint32_t kSmemBufs = Geom::kSmemBufs;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;
  constexpr uint32_t kSmemXCount = Geom::kSmemXCount;
  constexpr uint32_t kSumCols = (Trait::kMinGroups > 0u) ? Trait::kMinGroups : 1u;

  extern __shared__ __align__(16) uint8_t s_table[];
  __shared__ alignas(16) uint2 s_x[kSmemBufs][kSmemXCount];
  __shared__ alignas(16) float s_sum[kSmemBufs][kT][kSumCols];
  __shared__ float s_pow2[kSmemBufs][kT];
  __shared__ Exl3DirectScratch<kSmemBufs, kDirectExl3> s_direct;
  __shared__ uint8_t s_epi_hi[8];
  __shared__ uint32_t s_splitk_last;
  __shared__ uint32_t s_fin_last;
  if constexpr (!Trait::kOutHasHadamard) {
    (void)out_aux;
    (void)s_epi_hi;
  }
  if constexpr (!kFuseFinalize) {
    (void)topk_weights;
    (void)rb_done;
    (void)out;
    (void)s_fin_last;
  }

  // Static read-only LUT copy may overlap with predecessor tail before pdl_wait().
  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
  }

  pdl_wait();

  const bool has_remap = (expert_remap != nullptr);
  if (e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
      static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
      (has_remap && (remap_len == 0u || remap_len > kRouteMaxExperts ||
                     static_cast<uint64_t>(e_off) + static_cast<uint64_t>(remap_len) > 0x7FFFFFFFu)) ||
      (!has_remap && remap_len != 0u) ||
      y_stride < kShapeN || (y_stride & 7u) != 0u) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  if constexpr (kFuseFinalize) {
    if (has_remap || y_stride != kShapeN) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
  }
  const uint32_t expected_span = kFuseFinalize ? e_local : (has_remap ? remap_len : e_local);
  const uint32_t eff_y_stride = kFuseFinalize ? kShapeN : y_stride;

  const uint32_t row_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t tile = blockIdx.z;

  uint32_t expert = 0u;
  uint32_t live = 0u;
  const int32_t *pair_of_slot = nullptr;

  if constexpr (kDirect) {
    const uint32_t pairs = m * topk;
    if (tile >= pairs) return;
    if constexpr (kFuseFinalize) {
      if (!decode_local_expert(load_i32_coh(topk_ids + tile), e_off, e_local, expert)) {
        const uint32_t tok = tile / topk;
        if (split_idx == 0u && tile == tok * topk) {
          p1_moe_zero_if_no_local_expert<kShapeN, kTileN, kWarps, ActT>(
              topk_ids, out, tok, row_tile, topk, e_off, e_local);
        }
        return;
      }
    } else {
      uint32_t routed_e = 0u;
      if (!decode_local_expert(load_i32_coh(topk_ids + tile), e_off, expected_span, routed_e)) {
        return;
      }
      bool remap_bad = false;
      if (!resolve_remapped_expert(
              static_cast<int32_t>(routed_e), expert_remap, remap_len, e_local, expert, remap_bad)) {
        if (remap_bad && threadIdx.x == 0u) __trap();
        return;
      }
    }
    live = 1u;
  } else {
    const uint32_t num_tiles = static_cast<uint32_t>(load_i32_coh(meta + 0));
    const uint32_t meta_max_tiles = static_cast<uint32_t>(load_i32_coh(meta + 1));
    const uint32_t meta_pairs = static_cast<uint32_t>(load_i32_coh(meta + 2));
    const uint32_t meta_kt = static_cast<uint32_t>(load_i32_coh(meta + 3));
    const uint32_t meta_e_off = static_cast<uint32_t>(load_i32_coh(meta + 4));
    const uint32_t meta_e_local = static_cast<uint32_t>(load_i32_coh(meta + 5));
    if (meta_max_tiles != max_tiles || meta_pairs != m * topk || meta_kt != kT ||
        meta_e_off != e_off || meta_e_local != expected_span || num_tiles > max_tiles) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
    if (tile >= num_tiles) return;
    const int32_t *tile_expert = meta + kMetaHead;
    const int32_t *tile_live = tile_expert + max_tiles;
    pair_of_slot = tile_live + max_tiles + m * topk;
    live = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
    if (live == 0u || live > kT) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
    if constexpr (kFuseFinalize) {
      expert = static_cast<uint32_t>(load_i32_coh(tile_expert + tile));
      if (expert >= e_local) {
        if (threadIdx.x == 0u) __trap();
        return;
      }
    } else {
      bool remap_bad = false;
      if (!resolve_remapped_expert(
              load_i32_coh(tile_expert + tile), expert_remap, remap_len, e_local, expert, remap_bad)) {
        if (remap_bad && threadIdx.x == 0u) __trap();
        return;
      }
    }
  }

  // Preserve 256-element chunk split boundaries whenever kSplitK <= kShapeK / 256 (including
  // all scheduled calls and non-power-of-two K such as H=768, sk=2), only dropping to 128-element
  // granularity when kSplitK > kShapeK / 256.
  constexpr bool kDirect256Split = kDirectExl3 && (kSplitK <= kKB);
  constexpr uint32_t kSplitUnits = (kDirectExl3 && !kDirect256Split) ? (kShapeK / 128u) : kKB;
  const uint32_t u_begin =
      static_cast<uint32_t>((static_cast<uint64_t>(kSplitUnits) * split_idx) / kSplitK);
  const uint32_t u_end =
      static_cast<uint32_t>((static_cast<uint64_t>(kSplitUnits) * (split_idx + 1u)) / kSplitK);
  const uint32_t kc_begin = kDirect256Split ? (2u * u_begin) : u_begin;
  const uint32_t kc_end = kDirect256Split ? (2u * u_end) : u_end;
  if (kc_begin >= kc_end) return;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;

  const uint32_t global_row_base = row_tile * kTileN;

  const uint32_t copy_off =
      Trait::kNeedsTable ? Trait::template table_copy_offset<kCopies>(lane) : 0u;
  const uint8_t *table_ptr =
      Trait::kNeedsTable
          ? ((kCopies == 0u) ? reinterpret_cast<const uint8_t *>(g_table) : s_table)
          : nullptr;

  float y_acc_m0[kMT][4] = {};
  float y_acc_m2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t hi_mask = 0u;
  if constexpr (kDirectExl3) {
    (void)dscale;
    (void)table_ptr;
    (void)copy_off;
    (void)pair_of_slot;
    (void)s_sum;
    (void)y_acc_m2;
    compute_exl3_direct_tile<
        Trait, kShapeN, kShapeK, kTileN, kT, kActMul, ActT, ActAuxT, kDirect256Split, kActKind>(
        x, wire, act_aux, expert, tile, row_tile, kc_begin, kc_end, topk, clamp_limit,
        s_x, s_pow2, s_direct, y_acc_m0, hi_mask, expert_wire_ptrs);
  } else {
    (void)s_direct;
    // Inter-launch activation reads use coherent ActIO<ActT>::load8_coh (LDG.E.128, zero STRONG.GPU).
    constexpr bool kSingleTok = kDirect && (kMT == 1u);
    compute_decode_tile<
        Trait, kShapeN, kShapeK, kTileN, kT, kMode, kCopies, kActMul,
        ActT, ActAuxT, kPreHad, TokenSrc::kMoERouted, kActKind, kSingleTok>(
        x, wire, dscale, table_ptr, copy_off, act_aux, pair_of_slot,
        expert, tile, live, row_tile, kc_begin, kc_end, m, topk, clamp_limit,
        s_x, s_sum, s_pow2, y_acc_m0, y_acc_m2, &hi_mask, expert_wire_ptrs);
  }

  // Launch dependents only after the K-loop finishes so dependent CTAs overlap epilogue
  // retirement without stealing SM occupancy from our mainloop.
  if (threadIdx.x == 0u) pdl_launch_dependents();

  const uint32_t slot_base = kDirect ? tile : (tile * kT);
  const uint32_t max_slots = kDirect ? (m * topk) : (max_tiles * kT);

  bool is_final_tile = true;
  if constexpr (kMode == 0u) {
    if constexpr (Trait::kOutHasHadamard) {
      is_final_tile = p1_exl3_decode_epilogue<kShapeN, kTileN, kT, kSplitK, kFuseFinalize, ActT, OutAuxT>(
          y, split_partials, split_counters, out_aux, s_x, s_epi_hi, s_splitk_last,
          y_acc_m0, hi_mask, expert, global_row_base, row_tile, global_row_base,
          split_idx, tile, live, slot_base, max_slots, eff_y_stride);
    } else if constexpr (!kFuseFinalize && kSplitK == 1u && kMT > 1u) {
      constexpr uint32_t kEpiStride = kTileN + 8u;
      constexpr uint32_t kVecsPerRow = kTileN / 8u;
      constexpr uint32_t kMaxEpiTok = static_cast<uint32_t>(sizeof(s_x) / (kEpiStride * sizeof(ActT)));
      constexpr uint32_t kEpiMT_raw = kMaxEpiTok / 8u;
      constexpr uint32_t kEpiMT =
          (kEpiMT_raw >= kMT) ? kMT
                              : ((kEpiMT_raw >= 8u) ? 8u
                                                    : ((kEpiMT_raw >= 4u) ? 4u : ((kEpiMT_raw >= 2u) ? 2u : 1u)));
      static_assert(kEpiMT >= 1u && (kMT % kEpiMT == 0u));
      ActT *s_epi = reinterpret_cast<ActT *>(s_x);
      const uint32_t r_cta0 = wid * 16u + g;
      const uint32_t r_cta1 = r_cta0 + 8u;
      PRAGMA_UNROLL
      for (uint32_t base_mt = 0u; base_mt < kMT; base_mt += kEpiMT) {
        const uint32_t base_tok = 8u * base_mt;
        if (base_tok >= live) break;
        const uint32_t chunk_live = min(8u * kEpiMT, live - base_tok);
        __syncthreads();
        PRAGMA_UNROLL
        for (uint32_t lm = 0u; lm < kEpiMT; lm++) {
          const uint32_t mt = base_mt + lm;
          const uint32_t lt0 = 8u * lm + 2u * q, lt1 = lt0 + 1u;
          if (lt0 < chunk_live) {
            s_epi[lt0 * kEpiStride + r_cta0] = ActIO<ActT>::from_f32_rn(y_acc_m0[mt][0]);
            s_epi[lt0 * kEpiStride + r_cta1] = ActIO<ActT>::from_f32_rn(y_acc_m0[mt][2]);
          }
          if (lt1 < chunk_live) {
            s_epi[lt1 * kEpiStride + r_cta0] = ActIO<ActT>::from_f32_rn(y_acc_m0[mt][1]);
            s_epi[lt1 * kEpiStride + r_cta1] = ActIO<ActT>::from_f32_rn(y_acc_m0[mt][3]);
          }
        }
        __syncthreads();
        const uint32_t total_vecs = chunk_live * kVecsPerRow;
        for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kWarps * 32u) {
          const uint32_t ltok = idx / kVecsPerRow;
          const uint32_t col_v = idx & (kVecsPerRow - 1u);
          const uint4 v = *reinterpret_cast<const uint4 *>(s_epi + ltok * kEpiStride + col_v * 8u);
          *reinterpret_cast<uint4 *>(
              y + static_cast<size_t>(slot_base + base_tok + ltok) * y_stride + global_row_base + col_v * 8u) = v;
        }
      }
    } else {
      const uint32_t row0 = global_row_base + wid * 16u + g;
      const uint32_t row1 = row0 + 8u;
      PRAGMA_UNROLL
      for (uint32_t mt = 0u; mt < kMT; mt++) {
        const uint32_t t0 = 8u * mt + 2u * q, t1 = t0 + 1u;
        if (t0 < live) {
          if constexpr (kFuseFinalize) {
            store_partial_or_out_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row0, y_acc_m0[mt][0], split_idx, max_slots);
            store_partial_or_out_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row1, y_acc_m0[mt][2], split_idx, max_slots);
          } else {
            store_partial_or_out<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row0, y_acc_m0[mt][0], split_idx, max_slots, y_stride);
            store_partial_or_out<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row1, y_acc_m0[mt][2], split_idx, max_slots, y_stride);
          }
        }
        if (t1 < live) {
          if constexpr (kFuseFinalize) {
            store_partial_or_out_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row0, y_acc_m0[mt][1], split_idx, max_slots);
            store_partial_or_out_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row1, y_acc_m0[mt][3], split_idx, max_slots);
          } else {
            store_partial_or_out<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row0, y_acc_m0[mt][1], split_idx, max_slots, y_stride);
            store_partial_or_out<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row1, y_acc_m0[mt][3], split_idx, max_slots, y_stride);
          }
        }
      }
      if constexpr (kSplitK > 1u) {
        is_final_tile = splitk_cta_arrive_is_last<kSplitK>(split_counters, tile, row_tile, gridDim.x, s_splitk_last);
        if (is_final_tile) {
          PRAGMA_UNROLL
          for (uint32_t mt = 0u; mt < kMT; mt++) {
            const uint32_t t0 = 8u * mt + 2u * q, t1 = t0 + 1u;
            if (t0 < live) {
              if constexpr (kFuseFinalize) {
                reduce_splitk_val_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row0, max_slots);
                reduce_splitk_val_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row1, max_slots);
              } else {
                reduce_splitk_val<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row0, max_slots, y_stride);
                reduce_splitk_val<kShapeN, kSplitK>(y, split_partials, slot_base + t0, row1, max_slots, y_stride);
              }
            }
            if (t1 < live) {
              if constexpr (kFuseFinalize) {
                reduce_splitk_val_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row0, max_slots);
                reduce_splitk_val_cg<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row1, max_slots);
              } else {
                reduce_splitk_val<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row0, max_slots, y_stride);
                reduce_splitk_val<kShapeN, kSplitK>(y, split_partials, slot_base + t1, row1, max_slots, y_stride);
              }
            }
          }
        }
      }
    }
  } else {
    const uint32_t rowA = global_row_base + wid * 32u + lane;
    if constexpr (kFuseFinalize) {
      store_partial_or_out_cg<kShapeN, kSplitK>(y, split_partials, slot_base + 0u, rowA, y_acc_m2[0], split_idx, max_slots);
      if constexpr (!kDirect) {
        if (live > 1u) {
          store_partial_or_out_cg<kShapeN, kSplitK>(y, split_partials, slot_base + 1u, rowA, y_acc_m2[1], split_idx, max_slots);
        }
      }
    } else {
      store_partial_or_out<kShapeN, kSplitK>(y, split_partials, slot_base + 0u, rowA, y_acc_m2[0], split_idx, max_slots, y_stride);
      if constexpr (!kDirect) {
        if (live > 1u) {
          store_partial_or_out<kShapeN, kSplitK>(y, split_partials, slot_base + 1u, rowA, y_acc_m2[1], split_idx, max_slots, y_stride);
        }
      }
    }
    if constexpr (kSplitK > 1u) {
      is_final_tile = splitk_cta_arrive_is_last<kSplitK>(split_counters, tile, row_tile, gridDim.x, s_splitk_last);
      if (is_final_tile) {
        if constexpr (kFuseFinalize) {
          reduce_splitk_val_cg<kShapeN, kSplitK>(y, split_partials, slot_base + 0u, rowA, max_slots);
          if constexpr (!kDirect) {
            if (live > 1u) {
              reduce_splitk_val_cg<kShapeN, kSplitK>(y, split_partials, slot_base + 1u, rowA, max_slots);
            }
          }
        } else {
          reduce_splitk_val<kShapeN, kSplitK>(y, split_partials, slot_base + 0u, rowA, max_slots, y_stride);
          if constexpr (!kDirect) {
            if (live > 1u) {
              reduce_splitk_val<kShapeN, kSplitK>(y, split_partials, slot_base + 1u, rowA, max_slots, y_stride);
            }
          }
        }
      }
    }
  }

  if constexpr (kFuseFinalize) {
    if (is_final_tile) {
      p1_moe_fuse_finalize_epilogue<kShapeN, kTileN, kWarps, ActT>(
          y, topk_ids, topk_weights, rb_done, out, s_fin_last,
          tile, row_tile, global_row_base, topk, e_off, e_local);
    }
  }
}

}  // namespace sm120_unified
