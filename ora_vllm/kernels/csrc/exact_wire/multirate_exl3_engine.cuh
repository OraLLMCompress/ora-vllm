#pragma once

// Single-Launch Multi-Rate EXL3 MoE Decode & Prefill Engines (SM80..SM121).
//
// Dispatches a layer's exact set of EXL3 FormatTraits in one kernel launch per projection via
// CTA-uniform format-slot lookup (`fmt_slots[v_expert]`, bits 0..5 = slot index, bit 6 = skip su,
// bit 7 = skip sv) and virtual-expert indexing (`v_expert = expert + (is_up ? e_local : 0u)` when
// `kProjRb > 0` fuses gate + up into one launch). Reuses `compute_exl3_direct_tile`,
// `compute_decode_tile`, `p1_exl3_decode_epilogue`, `p1_moe_fuse_finalize_epilogue`,
// `run_exl3_prefill_kloop`, and `p1_exl3_prefill_epilogue` verbatim so uniform and multi-rate
// EXL3 share one math and epilogue implementation.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "decode_tile.cuh"
#include "format_trait.cuh"
#include "p1_engine.cuh"
#include "prefill_exl3_engine.cuh"

namespace sm120_unified {

template <class First, class... Rest>
struct MaxTraitWords {
  static constexpr uint32_t value =
      (First::kWords > MaxTraitWords<Rest...>::value) ? First::kWords : MaxTraitWords<Rest...>::value;
};

template <class Only>
struct MaxTraitWords<Only> {
  static constexpr uint32_t value = Only::kWords;
};

template <class First, class... Rest>
struct AllExl3Traits {
  static constexpr bool kSelf =
      First::kPrefillIsFp16 && First::kOutHasHadamard && First::kHasActTransform &&
      (First::kActKOrder == KOrder::kExl3) && !First::kHasDscale && !First::kNeedsTable &&
      !First::kSupportsMode2 && (First::kMinGroups == 0u);
  static constexpr bool value = kSelf && AllExl3Traits<Rest...>::value;
};

template <class Only>
struct AllExl3Traits<Only> {
  static constexpr bool value =
      Only::kPrefillIsFp16 && Only::kOutHasHadamard && Only::kHasActTransform &&
      (Only::kActKOrder == KOrder::kExl3) && !Only::kHasDscale && !Only::kNeedsTable &&
      !Only::kSupportsMode2 && (Only::kMinGroups == 0u);
};

// CTA-uniform compile-time dispatch over a layer's EXL3 FormatTrait pack.
// Caller must verify `slot < sizeof...(Traits)` before calling.
template <uint32_t kIdx, class First, class... Rest, class Fn>
CUDA_INLINE void dispatch_exl3_trait(uint32_t slot, Fn &&fn) {
  if constexpr (sizeof...(Rest) == 0u) {
    (void)slot;
    fn.template operator()<First>();
  } else if (slot == kIdx) {
    fn.template operator()<First>();
  } else {
    dispatch_exl3_trait<kIdx + 1u, Rest...>(slot, fn);
  }
}

// =================================================================================================
// 1. Multi-Rate EXL3 MoE Decode Kernel (Direct Option B + In-Tile & Pre-Had Grouped P1)
// =================================================================================================

template <
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    bool kActMul,
    typename ActT,
    typename ActAuxT,
    bool kDirect256Split,
    uint32_t kActKind>
struct MultiRateExl3DirectRunner {
  const ActT *x;
  ActAuxT act_aux;
  uint32_t v_expert;
  uint32_t tile;
  uint32_t local_row_tile;
  uint32_t kc_begin;
  uint32_t kc_end;
  uint32_t topk;
  float clamp_limit;
  uint2 (*__restrict__ s_x)[DecodeTileGeom<kTileN, kT, 0u>::kSmemXCount];
  float (*__restrict__ s_pow2)[kT];
  Exl3DirectScratch<DecodeTileGeom<kTileN, kT, 0u>::kSmemBufs, true> &s_direct;
  float (&y_acc_m0)[DecodeTileGeom<kTileN, kT, 0u>::kMT][4];
  uint32_t &hi_mask;
  const uint64_t *__restrict__ expert_wire_ptrs;

  template <class Trait>
  CUDA_INLINE void operator()() const {
    compute_exl3_direct_tile<
        Trait, kShapeN, kShapeK, kTileN, kT, kActMul, ActT, ActAuxT, kDirect256Split, kActKind>(
        x, nullptr, act_aux, v_expert, tile, local_row_tile, kc_begin, kc_end, topk, clamp_limit,
        s_x, s_pow2, s_direct, y_acc_m0, hi_mask, expert_wire_ptrs);
  }
};

template <
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    bool kActMul,
    typename ActT,
    typename ActAuxT,
    bool kPreHad,
    uint32_t kActKind,
    bool kSingleTok>
struct MultiRateExl3GroupedRunner {
  const typename SelectDecodeInAct<kPreHad, ActT>::type *x;
  ActAuxT act_aux;
  const int32_t *pair_of_slot;
  uint32_t v_expert;
  uint32_t tile;
  uint32_t live;
  uint32_t local_row_tile;
  uint32_t kc_begin;
  uint32_t kc_end;
  uint32_t m;
  uint32_t topk;
  float clamp_limit;
  uint2 (*__restrict__ s_x)[DecodeTileGeom<kTileN, kT, 0u>::kSmemXCount];
  float (*__restrict__ s_sum)[kT][1];
  float (*__restrict__ s_pow2)[kT];
  float (&y_acc_m0)[DecodeTileGeom<kTileN, kT, 0u>::kMT][4];
  float (&y_acc_m2)[4];
  uint32_t &hi_mask;
  const uint64_t *__restrict__ expert_wire_ptrs;

  template <class Trait>
  CUDA_INLINE void operator()() const {
    compute_decode_tile<
        Trait, kShapeN, kShapeK, kTileN, kT, /*kMode=*/0u, /*kCopies=*/0u, kActMul,
        ActT, ActAuxT, kPreHad, TokenSrc::kMoERouted, kActKind, kSingleTok>(
        x, nullptr, nullptr, nullptr, 0u, act_aux, pair_of_slot,
        v_expert, tile, live, local_row_tile, kc_begin, kc_end, m, topk, clamp_limit,
        s_x, s_sum, s_pow2, y_acc_m0, y_acc_m2, &hi_mask, expert_wire_ptrs);
  }
};

template <
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kSplitK,
    bool kActMul,
    bool kDirect,
    bool kFuseFinalize,
    typename ActT,
    typename ActAuxT,
    bool kPreHad,
    uint32_t kProjRb,
    uint32_t kActKind,
    class... Traits>
__global__ void __launch_bounds__(
    256,
    (kT >= 32u) ? 1 : ((kT == 8u && MaxTraitWords<Traits...>::value <= 32u) ? 3 : 2))
p1_moe_decode_multirate_exl3_kernel(
    const typename SelectDecodeInAct<kPreHad, ActT>::type *x,
    const uint64_t *__restrict__ expert_wire_ptrs,
    const uint8_t *__restrict__ fmt_slots,
    ActAuxT act_aux,
    Exl3OutAux out_aux,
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
    uint32_t y_stride) {
  static_assert(sizeof...(Traits) >= 1u && sizeof...(Traits) <= 64u,
                "Multi-rate EXL3 requires 1..64 FormatTraits");
  static_assert(AllExl3Traits<Traits...>::value,
                "p1_moe_decode_multirate_exl3_kernel requires EXL3 FormatTraits");
  static_assert(kTileN == 128u && kShapeN % 128u == 0u && kShapeK % 256u == 0u);
  static_assert(kT == 8u || kT == 16u || kT == 32u || kT == 64u);
  static_assert(kProjRb == 0u || (2u * kProjRb == kShapeN / 128u),
                "kProjRb must be 0 or half of kShapeN / 128");
  constexpr bool kDirectExl3 = (kDirect && !kPreHad);
  constexpr bool kHasAct = (kActKind != kMoeActNone);
  static_assert(kSplitK >= 1u && kSplitK <= 32u &&
                kSplitK <= (kDirectExl3 ? (kShapeK / 128u) : (kShapeK / 256u)));
  static_assert(!kFuseFinalize || (kDirect && kHasAct && kProjRb == 0u),
                "Multi-rate EXL3 kFuseFinalize requires direct w2 with kProjRb == 0");
  static_assert(!kPreHad || (!kDirect && !kHasAct),
                "Multi-rate EXL3 kPreHad requires grouped Mode 0 with kActKind=kMoeActNone");
  static_assert(!IsPtr<ActAuxT>::value, "Multi-rate EXL3 must pass ActAuxT by value");

  using Geom = DecodeTileGeom<kTileN, kT, 0u>;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kWarps = Geom::kWarps;
  constexpr uint32_t kMT = Geom::kMT;
  constexpr uint32_t kSmemBufs = Geom::kSmemBufs;
  constexpr uint32_t kSmemXCount = Geom::kSmemXCount;

  __shared__ alignas(16) uint2 s_x[kSmemBufs][kSmemXCount];
  __shared__ alignas(16) float s_sum[kSmemBufs][kT][1];
  __shared__ float s_pow2[kSmemBufs][kT];
  __shared__ Exl3DirectScratch<kSmemBufs, kDirectExl3> s_direct;
  __shared__ uint8_t s_epi_hi[8];
  __shared__ uint32_t s_splitk_last;
  __shared__ uint32_t s_fin_last;
  if constexpr (!kFuseFinalize) {
    (void)topk_weights;
    (void)rb_done;
    (void)out;
    (void)s_fin_last;
  }

  pdl_wait();

  if (expert_wire_ptrs == nullptr || fmt_slots == nullptr ||
      e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
      static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
      y_stride < kShapeN || (y_stride & 7u) != 0u) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  if constexpr (kFuseFinalize) {
    if (y_stride != kShapeN) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
  }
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
    if (!decode_local_expert(load_i32_coh(topk_ids + tile), e_off, e_local, expert)) {
      if constexpr (kFuseFinalize) {
        const uint32_t tok = tile / topk;
        if (split_idx == 0u && tile == tok * topk) {
          p1_moe_zero_if_no_local_expert<kShapeN, kTileN, kWarps, ActT>(
              topk_ids, out, tok, row_tile, topk, e_off, e_local);
        }
      }
      return;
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
        meta_e_off != e_off || meta_e_local != e_local || num_tiles > max_tiles) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
    if (tile >= num_tiles) return;
    const int32_t *tile_expert = meta + kMetaHead;
    const int32_t *tile_live = tile_expert + max_tiles;
    pair_of_slot = tile_live + max_tiles + m * topk;
    live = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
    expert = static_cast<uint32_t>(load_i32_coh(tile_expert + tile));
    if (live == 0u || live > kT || expert >= e_local) {
      if (threadIdx.x == 0u) __trap();
      return;
    }
  }

  constexpr bool kDirect256Split = kDirectExl3 && (kSplitK <= kKB);
  constexpr uint32_t kSplitUnits = (kDirectExl3 && !kDirect256Split) ? (kShapeK / 128u) : kKB;
  const uint32_t u_begin =
      static_cast<uint32_t>((static_cast<uint64_t>(kSplitUnits) * split_idx) / kSplitK);
  const uint32_t u_end =
      static_cast<uint32_t>((static_cast<uint64_t>(kSplitUnits) * (split_idx + 1u)) / kSplitK);
  const uint32_t kc_begin = kDirect256Split ? (2u * u_begin) : u_begin;
  const uint32_t kc_end = kDirect256Split ? (2u * u_end) : u_end;
  if (kc_begin >= kc_end) return;

  const uint32_t global_row_base = row_tile * kTileN;
  const bool is_up = (kProjRb > 0u) && (row_tile >= kProjRb);
  const uint32_t v_expert = expert + (is_up ? e_local : 0u);
  const uint32_t local_row_tile = is_up ? (row_tile - kProjRb) : row_tile;
  const uint32_t raw_slot = static_cast<uint32_t>(__ldg(fmt_slots + v_expert));
  const uint32_t slot = raw_slot & 0x3Fu;
  if (slot >= sizeof...(Traits)) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  ActAuxT v_act_aux = act_aux;
  if constexpr (!kPreHad) {
    if ((raw_slot & 0x40u) != 0u) v_act_aux = ActAuxT{nullptr, 0u};
  }
  const Exl3OutAux v_out_aux =
      ((raw_slot & 0x80u) != 0u) ? Exl3OutAux{nullptr, 0u} : out_aux;

  float y_acc_m0[kMT][4] = {};
  uint32_t hi_mask = 0u;
  if constexpr (kDirectExl3) {
    (void)pair_of_slot;
    (void)s_sum;
    MultiRateExl3DirectRunner<
        kShapeN, kShapeK, kTileN, kT, kActMul, ActT, ActAuxT, kDirect256Split, kActKind>
        runner{x, v_act_aux, v_expert, tile, local_row_tile, kc_begin, kc_end, topk, clamp_limit,
               s_x, s_pow2, s_direct, y_acc_m0, hi_mask, expert_wire_ptrs};
    dispatch_exl3_trait<0u, Traits...>(slot, runner);
  } else {
    (void)s_direct;
    float y_acc_m2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr bool kSingleTok = kDirect && (kMT == 1u);
    MultiRateExl3GroupedRunner<
        kShapeN, kShapeK, kTileN, kT, kActMul, ActT, ActAuxT, kPreHad, kActKind, kSingleTok>
        runner{x, v_act_aux, pair_of_slot, v_expert, tile, live, local_row_tile, kc_begin, kc_end,
               m, topk, clamp_limit, s_x, s_sum, s_pow2, y_acc_m0, y_acc_m2, hi_mask, expert_wire_ptrs};
    dispatch_exl3_trait<0u, Traits...>(slot, runner);
  }

  if (threadIdx.x == 0u) pdl_launch_dependents();

  const uint32_t slot_base = kDirect ? tile : (tile * kT);
  const uint32_t max_slots = kDirect ? (m * topk) : (max_tiles * kT);

  const bool is_final_tile = p1_exl3_decode_epilogue<
      kShapeN, kTileN, kT, kSplitK, kFuseFinalize, ActT, Exl3OutAux>(
      y, split_partials, split_counters, v_out_aux, s_x, s_epi_hi, s_splitk_last,
      y_acc_m0, hi_mask, v_expert, local_row_tile * 128u, row_tile, global_row_base,
      split_idx, tile, live, slot_base, max_slots, eff_y_stride);

  if constexpr (kFuseFinalize) {
    if (is_final_tile) {
      p1_moe_fuse_finalize_epilogue<kShapeN, kTileN, kWarps, ActT>(
          y, topk_ids, topk_weights, rb_done, out, s_fin_last,
          tile, row_tile, global_row_base, topk, e_off, e_local);
    }
  }
}

// =================================================================================================
// 2. Multi-Rate EXL3 Native FP16-MMA Grouped MoE Prefill Kernel (SM80..SM121)
// =================================================================================================

template <
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    bool kGroupedSrc,
    uint32_t kWarpsM,
    uint32_t kWarpsN>
struct MultiRateExl3PrefillRunner {
  const __half *xh;
  const uint32_t (&my_sr)[((kT * 8u + (kWarpsM * kWarpsN * 32u) - 1u) / (kWarpsM * kWarpsN * 32u))];
  const uint64_t *__restrict__ expert_wire_ptrs;
  uint32_t v_expert;
  uint32_t local_row_base;
  uint32_t slot_base;
  uint32_t live;
  uint2 (*__restrict__ s_x)[(kT / 8u) * 128u];
  float (&acc0)[(kT / 8u) / kWarpsM][4];
  float (&acc1)[(((kTileN / kWarpsN) / 16u) == 2u) ? ((kT / 8u) / kWarpsM) : 1u][4];

  template <class Trait>
  CUDA_INLINE void operator()() const {
    run_exl3_prefill_kloop<Trait, kShapeN, kShapeK, kTileN, kT, kGroupedSrc, kWarpsM, kWarpsN>(
        xh, my_sr, nullptr, expert_wire_ptrs, v_expert, local_row_base, slot_base, live,
        s_x, acc0, acc1);
  }
};

template <
    typename ActT,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    bool kGroupedSrc,
    uint32_t kWarpsM,
    uint32_t kWarpsN,
    uint32_t kProjRb,
    class... Traits>
__global__ void __launch_bounds__(
    kWarpsM * kWarpsN * 32u,
    (kWarpsM * kWarpsN <= 8u && (kTileN / kWarpsN) * (kT / kWarpsM) <= PF_EXL3_MIN_BLOCKS_AREA) ? 2 : 1)
p1_prefill_multirate_exl3_kernel(
    const __half *xh,
    const float *xh_pow2,
    const uint64_t *__restrict__ expert_wire_ptrs,
    const uint8_t *__restrict__ fmt_slots,
    Exl3OutAux out_aux,
    const int32_t *meta,
    ActT *__restrict__ y,
    uint32_t m,
    uint32_t topk,
    uint32_t e_off,
    uint32_t e_local,
    uint32_t max_tiles,
    uint32_t y_stride) {
  static_assert(sizeof...(Traits) >= 1u && sizeof...(Traits) <= 64u,
                "Multi-rate EXL3 prefill requires 1..64 FormatTraits");
  static_assert(AllExl3Traits<Traits...>::value,
                "p1_prefill_multirate_exl3_kernel requires EXL3 FormatTraits");
  static_assert(kShapeN % 128u == 0u && kShapeN % kTileN == 0u && kShapeK % 256u == 0u);
  static_assert(kTileN == 128u || kTileN == 256u);
  static_assert(kT == 16u || kT == 32u || kT == 64u);
  static_assert(kWarpsM * kWarpsN == 8u, "EXL3 prefill requires 8 warps/CTA for kEpiTok=8 epilogue");
  static_assert(kWarpsM == 1u || kWarpsM == 2u);
  static_assert(kWarpsN == 4u || kWarpsN == 8u);
  static_assert(kTileN % (kWarpsN * 16u) == 0u && kT % (kWarpsM * 8u) == 0u);
  static_assert(!(kTileN == 256u && kWarpsN == 4u), "256-wide EXL3 prefill requires kWarpsN == 8");
  static_assert(kProjRb == 0u || ((2u * kProjRb == kShapeN / 128u) && ((kProjRb * 128u) % kTileN == 0u)),
                "kProjRb must be 0 or an exact kTileN-aligned half of kShapeN / 128");

  constexpr uint32_t kWarps = kWarpsM * kWarpsN;
  constexpr uint32_t kThreads = kWarps * 32u;
  constexpr uint32_t kNStrips = (kTileN / kWarpsN) / 16u;
  static_assert(kNStrips == 1u || kNStrips == 2u);
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kMT_warp = kMT / kWarpsM;
  static_assert(kMT_warp >= 2u && (kMT_warp & 1u) == 0u);
  constexpr uint32_t kStages = 3u;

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
  const uint32_t pairs = m * topk;
  if (expert_wire_ptrs == nullptr || fmt_slots == nullptr ||
      e_local == 0u || e_local > kRouteMaxExperts || e_off > 0x7FFFFFFFu ||
      static_cast<uint64_t>(e_off) + static_cast<uint64_t>(e_local) > 0x7FFFFFFFu ||
      y_stride < kShapeN || (y_stride & 7u) != 0u ||
      meta_max_tiles != max_tiles || meta_pairs != pairs || meta_kt != kT ||
      meta_e_off != e_off || meta_e_local != e_local || num_tiles > max_tiles) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  if (tile >= num_tiles) return;

  const int32_t *tile_expert = meta + kMetaHead;
  const int32_t *tile_live = tile_expert + max_tiles;
  const int32_t *pair_of_slot = tile_live + max_tiles + pairs;
  const uint32_t live = static_cast<uint32_t>(load_i32_coh(tile_live + tile));
  const uint32_t expert = static_cast<uint32_t>(load_i32_coh(tile_expert + tile));
  if (live == 0u || live > kT || expert >= e_local) {
    if (threadIdx.x == 0u) __trap();
    return;
  }

  const uint32_t global_row_base = row_tile * kTileN;
  const bool is_up = (kProjRb > 0u) && (global_row_base >= kProjRb * 128u);
  const uint32_t v_expert = expert + (is_up ? e_local : 0u);
  const uint32_t local_row_base = is_up ? (global_row_base - kProjRb * 128u) : global_row_base;
  const uint32_t raw_slot = static_cast<uint32_t>(__ldg(fmt_slots + v_expert));
  const uint32_t slot = raw_slot & 0x3Fu;
  if (slot >= sizeof...(Traits)) {
    if (threadIdx.x == 0u) __trap();
    return;
  }
  const Exl3OutAux v_out_aux =
      ((raw_slot & 0x80u) != 0u) ? Exl3OutAux{nullptr, 0u} : out_aux;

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

  // Prime 3-stage K=64 cp_async_16_ca pipeline before dispatching to the active FormatTrait.
  stage_k64_f16<kShapeK, kT, kThreads, kGroupedSrc>(xh, my_sr, slot_base, live, 0u, s_x[0]);
  stage_k64_f16<kShapeK, kT, kThreads, kGroupedSrc>(xh, my_sr, slot_base, live, 1u, s_x[1]);

  float acc0[kMT_warp][4] = {};
  float acc1[(kNStrips == 2u) ? kMT_warp : 1u][4] = {};

  MultiRateExl3PrefillRunner<kShapeN, kShapeK, kTileN, kT, kGroupedSrc, kWarpsM, kWarpsN> runner{
      xh, my_sr, expert_wire_ptrs, v_expert, local_row_base, slot_base, live, s_x, acc0, acc1};
  dispatch_exl3_trait<0u, Traits...>(slot, runner);

  p1_exl3_prefill_epilogue<ActT, kTileN, kT, kWarpsM, kWarpsN>(
      y, v_out_aux, s_x, s_pow2, acc0, acc1, v_expert, local_row_base, global_row_base,
      slot_base, live, y_stride);
}

}  // namespace sm120_unified
