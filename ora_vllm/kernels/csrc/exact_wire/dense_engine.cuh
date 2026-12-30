#pragma once

// Format-Agnostic Dense Exact-Wire Engines (SM80..SM121 excluding SM10x/SM11x).
//
// Shares all 15 FormatTrait dequant headers (traits/*.cuh), common.cuh PTX/MMA/split-K primitives,
// and the decode mainloop (decode_tile.cuh::compute_decode_tile) with MoE while keeping MoE
// engines (p1_engine.cuh, prefill_bf16_engine.cuh) untouched so MoE cubins remain bit-identical.
//
// Entry points:
//   - dense_decode_kernel: Mode 0 (kT in {8, 16, 32, 64}) & Mode 2 (kT = 2), tile-indexed split-K
//   - dense_prefill_bf16_kernel: 4- or 8-warp multi-stage cp.async exact-BF16 prefill with optional tile-indexed split-K
//
// Both kernels:
//   - Zero MoE routing/meta overhead (src_row = tile * kT + tok at compile time)
//   - Support padded wire_n (kShapeN) with valid_n <= kShapeN, alignment-safe uint4/scalar stores,
//     optional natural-order bias read via coherent load_cg (PDL-safe) and added ONCE in FP32
//     after split-K reduction, and arbitrary y_stride >= valid_n
//   - Use tile-indexed split-K partials ((tile_id * kSplitK + split_idx) * kT + tok) * kTileN + local_row
//     so per-(device, slot, stream) workspaces have a fixed, N-independent, CUDA-graph-safe budget.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "decode_tile.cuh"
#include "dense_common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

// Large tiles (>512 output elements/warp, i.e. 256x32 and 128x64) need >128 regs under strict IEEE
// math + PDL-safe coherent loads on Q5_K/IQ3_S/IQ1_S; use minBlocks=1 so ptxas never spills, while
// 128x16, 128x32, and 256x16 keep minBlocks=2 (<=128 regs) and 4-warp 64x{16,32} keep minBlocks=4.
constexpr uint32_t kDensePrefillMinBlocksArea = 512u;

// Detect optional FormatTrait::kPrefillQtrSharesHalf without modifying shared format_trait.cuh
// (which EXL3 engines also include, preserving exact_exl3 tuning cell identities).
template <class Trait, class = void>
struct DensePrefillQtrSharesHalf {
  static constexpr bool value = false;
};

template <class Trait>
struct DensePrefillQtrSharesHalf<Trait, decltype(static_cast<void>(Trait::kPrefillQtrSharesHalf))> {
  static constexpr bool value = Trait::kPrefillQtrSharesHalf;
};

// =================================================================================================
// 1. Dense Decode Epilogue & Kernel (BF16 I/O, FP16-MMA mainloop via compute_decode_tile)
// =================================================================================================

template <
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kMode,
    uint32_t kSplitK>
CUDA_INLINE void dense_store_decode_epilogue(
    __nv_bfloat16 *__restrict__ y,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    const __nv_bfloat16 *__restrict__ bias,
    uint32_t &s_splitk_last,
    uint2 (&s_x)[DecodeTileGeom<kTileN, kT, kMode>::kSmemBufs]
               [DecodeTileGeom<kTileN, kT, kMode>::kSmemXCount],
    const float (&y_acc_m0)[DecodeTileGeom<kTileN, kT, kMode>::kMT][4],
    const float (&y_acc_m2)[4],
    uint32_t tile,
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t slot_base,
    uint32_t live,
    uint32_t valid_n,
    uint32_t y_stride) {
  using Geom = DecodeTileGeom<kTileN, kT, kMode>;
  constexpr uint32_t kWarps = Geom::kWarps;
  constexpr uint32_t kMT = Geom::kMT;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;
  const uint32_t global_row_base = row_tile * kTileN;

  auto load_bias_f32 = [&](uint32_t row) -> float {
    if (bias == nullptr || row >= valid_n) return 0.0f;
    return ActIO<__nv_bfloat16>::to_f32(ActIO<__nv_bfloat16>::load_cg(bias + row));
  };

  auto store_one = [&](uint32_t tok, uint32_t local_row, uint32_t row, float val, float b_val) {
    if (row >= valid_n) return;
    if constexpr (kSplitK == 1u) {
      y[static_cast<size_t>(slot_base + tok) * y_stride + row] =
          ActIO<__nv_bfloat16>::from_f32_rn(val + b_val);
    } else {
      (void)b_val;
      const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
      const size_t p_idx =
          ((tile_id * kSplitK + split_idx) * kT + tok) * kTileN + local_row;
      store_f32_cg(split_partials + p_idx, val);
    }
  };

  auto reduce_one = [&](uint32_t tok, uint32_t local_row, uint32_t row, float b_val) {
    if (row >= valid_n) return;
    const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
    const size_t tile_base = tile_id * kSplitK * kT * kTileN;
    const size_t elem_off = static_cast<size_t>(tok) * kTileN + local_row;
    float sum = 0.0f;
    PRAGMA_UNROLL
    for (uint32_t s = 0u; s < kSplitK; s++) {
      sum += load_f32_cg(
          split_partials + tile_base + static_cast<size_t>(s) * (kT * kTileN) + elem_off);
    }
    y[static_cast<size_t>(slot_base + tok) * y_stride + row] =
        ActIO<__nv_bfloat16>::from_f32_rn(sum + b_val);
  };

  if constexpr (kMode == 0u) {
    if constexpr (kSplitK == 1u && kMT > 1u) {
      constexpr uint32_t kEpiStride = kTileN + 8u;
      constexpr uint32_t kVecsPerRow = kTileN / 8u;
      constexpr uint32_t kMaxEpiTok =
          static_cast<uint32_t>(sizeof(s_x) / (kEpiStride * sizeof(__nv_bfloat16)));
      constexpr uint32_t kEpiMT_raw = kMaxEpiTok / 8u;
      constexpr uint32_t kEpiMT =
          (kEpiMT_raw >= kMT) ? kMT
          : ((kEpiMT_raw >= 8u) ? 8u
             : ((kEpiMT_raw >= 4u) ? 4u : ((kEpiMT_raw >= 2u) ? 2u : 1u)));
      static_assert(kEpiMT >= 1u && (kMT % kEpiMT == 0u));
      __nv_bfloat16 *s_epi = reinterpret_cast<__nv_bfloat16 *>(s_x);
      const uint32_t r_cta0 = wid * 16u + g;
      const uint32_t r_cta1 = r_cta0 + 8u;
      const float b0 = load_bias_f32(global_row_base + r_cta0);
      const float b1 = load_bias_f32(global_row_base + r_cta1);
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
            s_epi[lt0 * kEpiStride + r_cta0] = ActIO<__nv_bfloat16>::from_f32_rn(y_acc_m0[mt][0] + b0);
            s_epi[lt0 * kEpiStride + r_cta1] = ActIO<__nv_bfloat16>::from_f32_rn(y_acc_m0[mt][2] + b1);
          }
          if (lt1 < chunk_live) {
            s_epi[lt1 * kEpiStride + r_cta0] = ActIO<__nv_bfloat16>::from_f32_rn(y_acc_m0[mt][1] + b0);
            s_epi[lt1 * kEpiStride + r_cta1] = ActIO<__nv_bfloat16>::from_f32_rn(y_acc_m0[mt][3] + b1);
          }
        }
        __syncthreads();
        const uint32_t total_vecs = chunk_live * kVecsPerRow;
        for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kWarps * 32u) {
          const uint32_t ltok = idx / kVecsPerRow;
          const uint32_t col_v = idx & (kVecsPerRow - 1u);
          store_epi_vec8</*kHasValidN=*/true>(
              y,
              s_epi + ltok * kEpiStride + col_v * 8u,
              slot_base + base_tok + ltok,
              y_stride,
              global_row_base + col_v * 8u,
              valid_n);
        }
      }
    } else {
      const uint32_t lrow0 = wid * 16u + g;
      const uint32_t lrow1 = lrow0 + 8u;
      const uint32_t row0 = global_row_base + lrow0;
      const uint32_t row1 = global_row_base + lrow1;
      const float b0 = (kSplitK == 1u) ? load_bias_f32(row0) : 0.0f;
      const float b1 = (kSplitK == 1u) ? load_bias_f32(row1) : 0.0f;
      PRAGMA_UNROLL
      for (uint32_t mt = 0u; mt < kMT; mt++) {
        const uint32_t t0 = 8u * mt + 2u * q, t1 = t0 + 1u;
        if (t0 < live) {
          store_one(t0, lrow0, row0, y_acc_m0[mt][0], b0);
          store_one(t0, lrow1, row1, y_acc_m0[mt][2], b1);
        }
        if (t1 < live) {
          store_one(t1, lrow0, row0, y_acc_m0[mt][1], b0);
          store_one(t1, lrow1, row1, y_acc_m0[mt][3], b1);
        }
      }
      if constexpr (kSplitK > 1u) {
        if (splitk_cta_arrive_is_last<kSplitK>(
                split_counters, tile, row_tile, gridDim.x, s_splitk_last)) {
          const float rb0 = load_bias_f32(row0);
          const float rb1 = load_bias_f32(row1);
          PRAGMA_UNROLL
          for (uint32_t mt = 0u; mt < kMT; mt++) {
            const uint32_t t0 = 8u * mt + 2u * q, t1 = t0 + 1u;
            if (t0 < live) {
              reduce_one(t0, lrow0, row0, rb0);
              reduce_one(t0, lrow1, row1, rb1);
            }
            if (t1 < live) {
              reduce_one(t1, lrow0, row0, rb0);
              reduce_one(t1, lrow1, row1, rb1);
            }
          }
        }
      }
    }
  } else {
    const uint32_t lrowA = wid * 32u + lane;
    const uint32_t rowA = global_row_base + lrowA;
    const float bA = (kSplitK == 1u) ? load_bias_f32(rowA) : 0.0f;
    store_one(0u, lrowA, rowA, y_acc_m2[0], bA);
    if (live > 1u) {
      store_one(1u, lrowA, rowA, y_acc_m2[1], bA);
    }
    if constexpr (kSplitK > 1u) {
      if (splitk_cta_arrive_is_last<kSplitK>(
              split_counters, tile, row_tile, gridDim.x, s_splitk_last)) {
        const float rbA = load_bias_f32(rowA);
        reduce_one(0u, lrowA, rowA, rbA);
        if (live > 1u) {
          reduce_one(1u, lrowA, rowA, rbA);
        }
      }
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
    uint32_t kCopies>
__global__ void __launch_bounds__(
    DecodeTileGeom<kTileN, kT, kMode>::kWarps * 32u,
    (DecodeTileGeom<kTileN, kT, kMode>::kWarps <= 4u)
        ? 4
        : ((kMode == 0u && kT >= 32u) ? 1 : 2))
dense_decode_kernel(
    const __nv_bfloat16 *x,
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const void *__restrict__ g_table,
    const __nv_bfloat16 *__restrict__ bias,
    __nv_bfloat16 *__restrict__ y,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t m,
    uint32_t valid_n,
    uint32_t y_stride) {
  static_assert(kShapeN % 128u == 0u && kShapeN % kTileN == 0u && kShapeK % 256u == 0u);
  static_assert(kSplitK >= 1u && kSplitK <= (kShapeK / 256u));
  static_assert(kTileN == 32u || kTileN == 64u || kTileN == 128u || (kMode == 0u && kTileN == 256u));
  static_assert((kMode == 0u && (kT == 8u || kT == 16u || kT == 32u || kT == 64u)) ||
                (kMode == 2u && kT == 2u));
  static_assert(kMode == 0u || Trait::kSupportsMode2, "FormatTrait does not support Mode 2");
  static_assert(!Trait::kHasActTransform && !Trait::kHasOutTransform,
                "dense_decode_kernel serves GGUF exact_wire traits (no Hadamard transforms)");
  static_assert(Trait::kWords == 4u * Trait::kUnits + Trait::kTail);

  using Geom = DecodeTileGeom<kTileN, kT, kMode>;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kMT = Geom::kMT;
  constexpr uint32_t kSmemBufs = Geom::kSmemBufs;
  constexpr uint32_t kSmemXCount = Geom::kSmemXCount;
  constexpr uint32_t kSumCols = (Trait::kMinGroups > 0u) ? Trait::kMinGroups : 1u;

  extern __shared__ __align__(16) uint8_t s_table[];
  __shared__ alignas(16) uint2 s_x[kSmemBufs][kSmemXCount];
  __shared__ alignas(16) float s_sum[kSmemBufs][kT][kSumCols];
  __shared__ float s_pow2[kSmemBufs][kT];
  __shared__ uint32_t s_splitk_last;

  // Static read-only LUT staging may overlap predecessor tail before pdl_wait().
  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
  }

  pdl_wait();

  if (valid_n == 0u || valid_n > kShapeN || y_stride < valid_n) {
    if (threadIdx.x == 0u) __trap();
    return;
  }

  const uint32_t row_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t tile = blockIdx.z;

  const uint32_t slot_base = tile * kT;
  if (slot_base >= m) return;
  const uint32_t live = min(kT, m - slot_base);

  const uint32_t kc_begin =
      static_cast<uint32_t>((static_cast<uint64_t>(kKB) * split_idx) / kSplitK);
  const uint32_t kc_end =
      static_cast<uint32_t>((static_cast<uint64_t>(kKB) * (split_idx + 1u)) / kSplitK);
  if (kc_begin >= kc_end) return;

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t copy_off =
      Trait::kNeedsTable ? Trait::template table_copy_offset<kCopies>(lane) : 0u;
  const uint8_t *table_ptr =
      Trait::kNeedsTable
          ? ((kCopies == 0u) ? reinterpret_cast<const uint8_t *>(g_table) : s_table)
          : nullptr;

  float y_acc_m0[kMT][4] = {};
  float y_acc_m2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  compute_decode_tile<
      Trait, kShapeN, kShapeK, kTileN, kT, kMode, kCopies, /*kActMul=*/false,
      __nv_bfloat16, const void *, /*kPreHad=*/false, TokenSrc::kDense>(
      x, wire, dscale, table_ptr, copy_off, nullptr, nullptr,
      /*expert=*/0u, tile, live, row_tile, kc_begin, kc_end, m, /*topk=*/1u, /*clamp_limit=*/0.0f,
      s_x, s_sum, s_pow2, y_acc_m0, y_acc_m2, nullptr);

  if (threadIdx.x == 0u) pdl_launch_dependents();

  dense_store_decode_epilogue<kTileN, kT, kMode, kSplitK>(
      y, split_partials, split_counters, bias, s_splitk_last, s_x, y_acc_m0, y_acc_m2,
      tile, row_tile, split_idx, slot_base, live, valid_n, y_stride);
}

// =================================================================================================
// 2. Dense Exact-BF16 Prefill Engine (4 or 8 warps, multi-stage cp.async, split-K)
// =================================================================================================

// Stage width in K=64 quarters (1 -> 3-stage K=64, 2 -> 2-stage K=128, 4 -> 2-stage K=256):
// - Wide 2-strip tiles (kTileN=256) and tall kT=64 tiles keep 3-stage K=64 to stay within
//   compact static SMEM across SM80..SM121.
// - At kT=16, formats whose load_prefill_qtr depends only on qk >> 1 (IQ1_S/M, IQ2_S, Q2_K, Q6_K)
//   use 2-stage K=256 (1 barrier/chunk; both halves hoist before the barrier when 2*sizeof(Qtr)<=32B,
//   else half 0 hoists before the barrier and half 1 loads after) whenever total SMEM preserves CTA
//   residency (all kTileN=128 tiles and zero-LUT kTileN=64 tiles).
// - All other kT in {16, 32} single-strip tiles use 2-stage K=128 (2 barriers/chunk, <=16 KiB
//   static SMEM, avoiding SMEM-limited occupancy drops on 4-warp kTileN=64 tiles with LUTs).
template <class Trait, uint32_t kTileN, uint32_t kT, uint32_t kCopies>
constexpr uint32_t dense_prefill_stage_qtrs() {
  using Geom = DensePrefillGeom<kTileN>;
  if constexpr (Geom::kNStrips == 2u || kT >= 64u) {
    return 1u;
  } else if constexpr (kT == 16u && DensePrefillQtrSharesHalf<Trait>::value &&
                       !(kTileN == 64u && Trait::kNeedsTable && kCopies > 0u)) {
    return 4u;
  } else {
    return 2u;
  }
}

template <uint32_t kTileN, uint32_t kT>
constexpr uint32_t dense_prefill_default_min_blocks() {
  return (kTileN == 64u)
             ? ((kT <= 32u) ? 4u : 2u)
             : (((kTileN / 8u) * kT <= kDensePrefillMinBlocksArea) ? 2u : 1u);
}

// Schedule presets for dense_prefill_bf16_kernel:
//   0 = default (exact shipped minBlocks, stage width, and stage count)
//   1 = deep_stage (3-stage K=128 ring on tiles whose default stage width is 2 quarters;
//       every nonempty K-chunk split has >= 2 groups so the 2-group preload stays in bounds)
//   2 = low_occ (halves __launch_bounds__ minBlocks when default minBlocks > 1)
template <class Trait, uint32_t kTileN, uint32_t kT, uint32_t kCopies, uint32_t kSchedule>
struct DensePrefillSchedule {
  static constexpr uint32_t kDefaultMinBlocks = dense_prefill_default_min_blocks<kTileN, kT>();
  static constexpr uint32_t kDefaultQtrs = dense_prefill_stage_qtrs<Trait, kTileN, kT, kCopies>();
  static constexpr uint32_t kDefaultStages = (kDefaultQtrs == 1u) ? 3u : 2u;

  static_assert(kSchedule == 0u || kSchedule == 1u || kSchedule == 2u,
                "invalid small prefill schedule preset (expected 0, 1, or 2)");
  static_assert(kSchedule != 1u || kDefaultQtrs == 2u,
                "deep_stage (schedule=1) requires default kQtrsPerStage == 2");
  static_assert(kSchedule != 2u || kDefaultMinBlocks > 1u,
                "low_occ (schedule=2) requires default minBlocks > 1");

  static constexpr uint32_t kMinBlocks =
      (kSchedule == 2u) ? (kDefaultMinBlocks / 2u) : kDefaultMinBlocks;
  static constexpr uint32_t kQtrsPerStage = kDefaultQtrs;
  static constexpr uint32_t kStages = (kSchedule == 1u) ? 3u : kDefaultStages;
};

// Schedule presets for dense_prefill_bf16_shared_kernel (kT = 256):
//   0 = default (unroll qk=0..3 on SM120+ when kKB >= 4 * kSplitK, rolled otherwise)
//   3 = flip_unroll (toggles kUnrollQk relative to default)
template <uint32_t kKB, uint32_t kSplitK, uint32_t kSchedule>
struct DenseSharedPrefillSchedule {
  static_assert(kSchedule == 0u || kSchedule == 3u,
                "invalid shared prefill schedule preset (expected 0 or 3)");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  static constexpr bool kDefaultUnrollQk = (kKB >= 4u * kSplitK);
#else
  static constexpr bool kDefaultUnrollQk = false;
#endif
  static constexpr bool kUnrollQk = (kSchedule == 3u) ? !kDefaultUnrollQk : kDefaultUnrollQk;
};

template <uint32_t kShapeK, uint32_t kT, uint32_t kThreads>
CUDA_INLINE void dense_stage_k64_bf16_nocommit(
    const __nv_bfloat16 *x,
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
    const __nv_bfloat16 *src =
        valid ? (x + static_cast<size_t>(slot_base + tok) * kShapeK + st_col) : x;
    cp_async_16_ca(&s_x_buf[mt * 128u + ks_v * 32u + 4u * ts + q_off], src, valid);
  }
}

template <uint32_t kShapeK, uint32_t kT, uint32_t kThreads, uint32_t kQtrs>
CUDA_INLINE void dense_stage_bf16_group(
    const __nv_bfloat16 *x,
    uint32_t slot_base,
    uint32_t live,
    uint32_t st_base,
    uint2 *__restrict__ s_x_stage) {
  constexpr uint32_t kQtrElems = (kT / 8u) * 128u;
  PRAGMA_UNROLL
  for (uint32_t q = 0u; q < kQtrs; q++) {
    dense_stage_k64_bf16_nocommit<kShapeK, kT, kThreads>(
        x, slot_base, live, st_base + q, s_x_stage + q * kQtrElems);
  }
  cp_async_commit();
}

template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kSplitK,
    uint32_t kCopies,
    uint32_t kSchedule = 0u>
__global__ void __launch_bounds__(
    DensePrefillGeom<kTileN>::kThreads,
    DensePrefillSchedule<Trait, kTileN, kT, kCopies, kSchedule>::kMinBlocks)
dense_prefill_bf16_kernel(
    const __nv_bfloat16 *x,
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const void *__restrict__ g_table,
    const __nv_bfloat16 *__restrict__ bias,
    __nv_bfloat16 *__restrict__ y,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t m,
    uint32_t valid_n,
    uint32_t y_stride) {
  static_assert(Trait::kHasPrefillBf16, "FormatTrait must implement BF16 prefill hooks");
  static_assert(kShapeN % 128u == 0u && kShapeN % kTileN == 0u && kShapeK % 256u == 0u);
  static_assert(kSplitK >= 1u && kSplitK <= (kShapeK / 256u));
  static_assert(kT == 16u || kT == 32u || kT == 64u);
  static_assert(Trait::kWords == 4u * Trait::kUnits + Trait::kTail);

  using Geom = DensePrefillGeom<kTileN>;
  using Sched = DensePrefillSchedule<Trait, kTileN, kT, kCopies, kSchedule>;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kThreads = Geom::kThreads;
  constexpr uint32_t kNStrips = Geom::kNStrips;
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kQtrElems = kMT * 128u;
  constexpr uint32_t kQtrsPerStage = Sched::kQtrsPerStage;
  constexpr uint32_t kStages = Sched::kStages;
  constexpr uint32_t kGroupsPerChunk = 4u / kQtrsPerStage;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;
  static_assert(kQtrsPerStage == 1u || kQtrsPerStage == 2u || kQtrsPerStage == 4u);
  static_assert(kStages == 2u || kStages == 3u);
  static_assert(kStages != 3u || kGroupsPerChunk >= 2u,
                "3-stage ring requires >= 2 groups per chunk so 2-group preload stays in bounds");

  extern __shared__ __align__(16) uint8_t s_table[];
  __shared__ alignas(16) uint2 s_x[kStages][kQtrsPerStage * kQtrElems];
  __shared__ uint32_t s_splitk_last;

  // Static read-only LUT staging may overlap predecessor tail before pdl_wait().
  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
    __syncthreads();
  }

  pdl_wait();

  DENSE_INIT_CTA_COORDS(kShapeN, kShapeK, kT, kSplitK);

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t copy_off = dense_table_copy_off<Trait, kCopies>(lane);
  const uint8_t *table_ptr = dense_table_ptr<Trait, kCopies>(g_table, s_table);

  float acc0[kMT][4] = {};
  float acc1[kNStrips == 2u ? kMT : 1u][4] = {};

  const uint32_t grp_begin = ((kSplitK == 1u) ? 0u : kc_begin) * kGroupsPerChunk;
  const uint32_t grp_end = ((kSplitK == 1u) ? kKB : kc_end) * kGroupsPerChunk;

  dense_stage_bf16_group<kShapeK, kT, kThreads, kQtrsPerStage>(
      x, slot_base, live, grp_begin * kQtrsPerStage, s_x[0]);
  if constexpr (kStages == 3u) {
    dense_stage_bf16_group<kShapeK, kT, kThreads, kQtrsPerStage>(
        x, slot_base, live, (grp_begin + 1u) * kQtrsPerStage, s_x[1]);
  }

  const uint32_t global_row_base = row_tile * kTileN;
  const uint32_t warp_row_base = global_row_base + wid * (16u * kNStrips);
  const uint32_t rb_w = warp_row_base >> 7;
  const uint32_t r0 = warp_row_base & 127u;
  const uint32_t *rb_wire =
      reinterpret_cast<const uint32_t *>(wire) + static_cast<size_t>(rb_w * kKB) * kChunkWords;
  const half *rb_dscale =
      Trait::kHasDscale ? (dscale + static_cast<size_t>(rb_w * kKB) * 128u) : nullptr;

  uint32_t cur_buf = 0u;
  const uint32_t kc_lo = (kSplitK == 1u) ? 0u : kc_begin;
  const uint32_t kc_hi = (kSplitK == 1u) ? kKB : kc_end;

  auto run_quarter_mma = [&](const typename Trait::PrefillHdr &hdr0,
                             const typename Trait::PrefillHdr &hdr1,
                             const typename Trait::PrefillQtr &qtr0,
                             const typename Trait::PrefillQtr &qtr1,
                             uint32_t qk,
                             const uint2 *sx_cur) {
    PRAGMA_UNROLL
    for (uint32_t ks_in = 0u; ks_in < 4u; ks_in++) {
      uint32_t a0[4];
      uint32_t a1[4];
      Trait::template decode_k16_bf16<kCopies>(
          qtr0, table_ptr, copy_off, lane, hdr0, qk, ks_in, a0);
      if constexpr (kNStrips == 2u) {
        Trait::template decode_k16_bf16<kCopies>(
            qtr1, table_ptr, copy_off, lane, hdr1, qk, ks_in, a1);
      }
      const uint32_t sl = lane ^ (ks_in << 2);
      const uint2 *sx_ks = sx_cur + ks_in * 32u + sl;
      uint2 xv0 = sx_ks[0];
      uint2 xv1 = sx_ks[128u];
      PRAGMA_UNROLL
      for (uint32_t mt = 0u; mt < kMT; mt += 2u) {
        uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
        if (mt + 2u < kMT) {
          nx0 = sx_ks[(mt + 2u) * 128u];
          nx1 = sx_ks[(mt + 3u) * 128u];
        }
        const uint32_t b0[2] = {xv0.x, xv0.y};
        const uint32_t b1[2] = {xv1.x, xv1.y};
        mma_m16n8k16_f32_bf16(a0, b0, acc0[mt]);
        mma_m16n8k16_f32_bf16(a0, b1, acc0[mt + 1u]);
        if constexpr (kNStrips == 2u) {
          mma_m16n8k16_f32_bf16(a1, b0, acc1[mt]);
          mma_m16n8k16_f32_bf16(a1, b1, acc1[mt + 1u]);
        }
        xv0 = nx0;
        xv1 = nx1;
      }
    }
  };

#pragma unroll 1
  for (uint32_t kc = kc_lo; kc < kc_hi; kc++) {
    if constexpr (kKB <= 2u && kNStrips == 1u) {
      asm volatile("" : "+r"(kc));
    }
    const uint32_t *chunk_ptr = rb_wire + static_cast<size_t>(kc) * kChunkWords;
    const half *d_ptr = Trait::kHasDscale ? (rb_dscale + static_cast<size_t>(kc) * 128u) : nullptr;
    const typename Trait::PrefillHdr hdr0 = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0, lane);
    typename Trait::PrefillHdr hdr1{};
    if constexpr (kNStrips == 2u) {
      hdr1 = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0 + 16u, lane);
    }

    constexpr uint32_t kLoadStep =
        (DensePrefillQtrSharesHalf<Trait>::value && kQtrsPerStage >= 2u) ? 2u : 1u;
    constexpr uint32_t kNumLoads = kQtrsPerStage / kLoadStep;
    static_assert(kNumLoads == 1u || kNumLoads == 2u);
    // Multi-load groups only occur on single-strip (kNStrips==1, kT<=32) multi-quarter stages.
    static_assert(kNStrips == 1u || (kQtrsPerStage == 1u && kNumLoads == 1u));
    constexpr bool kHoistAllInGroup =
        (kNumLoads == 2u) && (2u * sizeof(typename Trait::PrefillQtr) <= 32u);

    PRAGMA_UNROLL
    for (uint32_t grp = 0u; grp < kGroupsPerChunk; grp++) {
      const uint32_t g_idx = kc * kGroupsPerChunk + grp;
      const uint32_t qk_base = grp * kQtrsPerStage;

      typename Trait::PrefillQtr qtr0_arr[kHoistAllInGroup ? 2u : 1u];
      typename Trait::PrefillQtr qtr1{};
      if constexpr (kHoistAllInGroup) {
        qtr0_arr[0] = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr0, qk_base);
        qtr0_arr[1] = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr0, qk_base + kLoadStep);
      } else {
        qtr0_arr[0] = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr0, qk_base);
        if constexpr (kNStrips == 2u) {
          qtr1 = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0 + 16u, lane, hdr1, qk_base);
        }
      }

      if constexpr (kStages == 3u) {
        if (g_idx + 1u < grp_end) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint32_t buf_use = cur_buf;
      if constexpr (kStages == 3u) {
        cur_buf = (cur_buf == 2u) ? 0u : (cur_buf + 1u);
      } else {
        cur_buf ^= 1u;
      }
      const uint32_t issue_grp = g_idx + (kStages - 1u);
      if (issue_grp < grp_end) {
        const uint32_t issue_buf =
            (kStages == 3u) ? ((buf_use == 0u) ? 2u : (buf_use - 1u)) : (buf_use ^ 1u);
        dense_stage_bf16_group<kShapeK, kT, kThreads, kQtrsPerStage>(
            x, slot_base, live, issue_grp * kQtrsPerStage, s_x[issue_buf]);
      }

      const uint2 *sx_grp = s_x[buf_use];
      if constexpr (kHoistAllInGroup) {
        PRAGMA_UNROLL
        for (uint32_t sub = 0u; sub < kQtrsPerStage; sub++) {
          run_quarter_mma(
              hdr0, hdr1, qtr0_arr[sub / kLoadStep], qtr1,
              qk_base + sub, sx_grp + sub * kQtrElems);
        }
      } else {
        PRAGMA_UNROLL
        for (uint32_t li = 0u; li < kNumLoads; li++) {
          const typename Trait::PrefillQtr cur0 =
              (li == 0u) ? qtr0_arr[0]
                         : Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr0, qk_base + li * kLoadStep);
          PRAGMA_UNROLL
          for (uint32_t s = 0u; s < kLoadStep; s++) {
            const uint32_t sub = li * kLoadStep + s;
            run_quarter_mma(hdr0, hdr1, cur0, qtr1, qk_base + sub, sx_grp + sub * kQtrElems);
          }
        }
      }
    }
  }

  if (threadIdx.x == 0u) pdl_launch_dependents();

  if constexpr (kSplitK == 1u) {
    (void)split_partials;
    (void)split_counters;
    (void)s_splitk_last;
    dense_store_prefill_bf16_epilogue<kTileN, kT>(
        y, bias, s_x, acc0, acc1, row_tile, slot_base, live, valid_n, y_stride);
  } else {
    dense_store_prefill_bf16_splitk_epilogue<kTileN, kT, kSplitK>(
        y, bias, split_partials, split_counters, s_splitk_last, acc0, acc1,
        tile, row_tile, split_idx, slot_base, live, valid_n, y_stride);
  }
}

// =================================================================================================
// 3. Shared-Tile Dense Exact-BF16 Prefill Engine (256M x 128N x 32K x 3-stage, 4M x 2N warps)
// =================================================================================================
// All 8 warps cooperatively decode 128 rows (16 rows/warp) into double-buffered s_w[2][2][8][32]
// (16 KiB static SMEM) and reuse those decoded BF16 weights across 4 M-warps (64 rows/warp, 4x
// decode amortization vs kT=64). Dynamic SMEM carries s_x (48 KiB) + optional LUT (<= 8 KiB for
// IQ2_S at kCopies<=1), keeping static SMEM <= 16.5 KiB (< 48 KiB limit) and total SMEM <= 72 KiB
// (<= 99 KiB opt-in limit across all SM80..SM121 targets).

template <uint32_t kShapeK>
CUDA_INLINE void dense_stage_k32_bf16_one(
    const __nv_bfloat16 *x,
    uint32_t slot_base,
    uint32_t live,
    uint32_t st32,
    uint32_t it,
    uint2 *__restrict__ s_x_buf) {
  const uint32_t v = threadIdx.x & 3u;
  const uint32_t ks_v = v >> 1;
  const uint32_t q_off = (v & 1u) << 1;
  const uint32_t st_col = st32 * 32u + v * 8u;
  const uint32_t idx = it * 256u + threadIdx.x;
  const uint32_t tok = idx >> 2;
  const uint32_t mt = tok >> 3;
  const uint32_t ts = (tok & 7u) ^ ks_v;
  const bool valid = (tok < live);
  const __nv_bfloat16 *src =
      valid ? (x + static_cast<size_t>(slot_base + tok) * kShapeK + st_col) : x;
  cp_async_16_ca(&s_x_buf[mt * 64u + ks_v * 32u + 4u * ts + q_off], src, valid);
}

template <uint32_t kShapeK>
CUDA_INLINE void dense_stage_k32_bf16_all(
    const __nv_bfloat16 *x,
    uint32_t slot_base,
    uint32_t live,
    uint32_t st32,
    uint2 *__restrict__ s_x_buf) {
  PRAGMA_UNROLL
  for (uint32_t it = 0u; it < 4u; it++) {
    dense_stage_k32_bf16_one<kShapeK>(x, slot_base, live, st32, it, s_x_buf);
  }
  cp_async_commit();
}

CUDA_INLINE void dense_store_prefill_bf16_shared_epilogue(
    __nv_bfloat16 *__restrict__ y,
    const __nv_bfloat16 *__restrict__ bias,
    uint2 (*s_x)[32u * 64u],
    const float (&acc)[4u][8u][4],
    uint32_t row_tile,
    uint32_t slot_base,
    uint32_t live,
    uint32_t valid_n,
    uint32_t y_stride) {
  constexpr uint32_t kTileN = 128u;
  constexpr uint32_t kThreads = 256u;
  constexpr uint32_t kEpiStride = kTileN + 8u;
  constexpr uint32_t kVecsPerRow = kTileN / 8u;
  static_assert(128u * kEpiStride * sizeof(__nv_bfloat16) <= 3u * 32u * 64u * sizeof(uint2));

  __nv_bfloat16 *s_epi = reinterpret_cast<__nv_bfloat16 *>(s_x);
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n_warp = wid & 1u;
  const uint32_t m_warp = wid >> 1;
  const uint32_t s0 = 4u * n_warp;
  const uint32_t epi_g = lane >> 2;
  const uint32_t epi_q = lane & 3u;
  const uint32_t r_cta0 = s0 * 16u + epi_g;
  const uint32_t global_row_base = row_tile * kTileN;

  PRAGMA_UNROLL
  for (uint32_t pass = 0u; pass < 2u; pass++) {
    const uint32_t base_tok = pass * 128u;
    if (base_tok >= live) break;
    const uint32_t chunk_live = min(128u, live - base_tok);
    __syncthreads();
    if ((m_warp >> 1) == pass) {
      float b0[4] = {};
      float b1[4] = {};
      if (bias != nullptr) {
        PRAGMA_UNROLL
        for (uint32_t s = 0u; s < 4u; s++) {
          const uint32_t row0 = global_row_base + r_cta0 + s * 16u;
          if (row0 < valid_n) {
            b0[s] = ActIO<__nv_bfloat16>::to_f32(ActIO<__nv_bfloat16>::load_cg(bias + row0));
          }
          if (row0 + 8u < valid_n) {
            b1[s] = ActIO<__nv_bfloat16>::to_f32(ActIO<__nv_bfloat16>::load_cg(bias + row0 + 8u));
          }
        }
      }
      const uint32_t sub_m = m_warp & 1u;
      PRAGMA_UNROLL
      for (uint32_t lm = 0u; lm < 8u; lm++) {
        const uint32_t lt0 = sub_m * 64u + 8u * lm + 2u * epi_q;
        const uint32_t lt1 = lt0 + 1u;
        if (lt0 < chunk_live) {
          PRAGMA_UNROLL
          for (uint32_t s = 0u; s < 4u; s++) {
            s_epi[lt0 * kEpiStride + r_cta0 + s * 16u] = f32_to_bf16_rn(acc[s][lm][0] + b0[s]);
            s_epi[lt0 * kEpiStride + r_cta0 + s * 16u + 8u] = f32_to_bf16_rn(acc[s][lm][2] + b1[s]);
          }
        }
        if (lt1 < chunk_live) {
          PRAGMA_UNROLL
          for (uint32_t s = 0u; s < 4u; s++) {
            s_epi[lt1 * kEpiStride + r_cta0 + s * 16u] = f32_to_bf16_rn(acc[s][lm][1] + b0[s]);
            s_epi[lt1 * kEpiStride + r_cta0 + s * 16u + 8u] = f32_to_bf16_rn(acc[s][lm][3] + b1[s]);
          }
        }
      }
    }
    __syncthreads();
    const uint32_t total_vecs = chunk_live * kVecsPerRow;
    for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kThreads) {
      const uint32_t ltok = idx / kVecsPerRow;
      const uint32_t col_v = idx & (kVecsPerRow - 1u);
      store_epi_vec8</*kHasValidN=*/true>(
          y,
          s_epi + ltok * kEpiStride + col_v * 8u,
          slot_base + base_tok + ltok,
          y_stride,
          global_row_base + col_v * 8u,
          valid_n);
    }
  }
}

template <uint32_t kSplitK>
CUDA_INLINE void dense_store_prefill_bf16_shared_splitk_epilogue(
    __nv_bfloat16 *__restrict__ y,
    const __nv_bfloat16 *__restrict__ bias,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t &s_splitk_last,
    const float (&acc)[4u][8u][4],
    uint32_t tile,
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t slot_base,
    uint32_t live,
    uint32_t valid_n,
    uint32_t y_stride) {
  constexpr uint32_t kTileN = 128u;
  constexpr uint32_t kT = 256u;
  constexpr uint32_t kTileElems = kT * kTileN;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n_warp = wid & 1u;
  const uint32_t m_warp = wid >> 1;
  const uint32_t r_cta0 = (4u * n_warp) * 16u + (lane >> 2);
  const uint32_t q = lane & 3u;
  const uint32_t tok_base = m_warp * 64u;

  const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
  const size_t tile_base = tile_id * kSplitK * kTileElems;
  float *my_dst = split_partials + tile_base + static_cast<size_t>(split_idx) * kTileElems;

  auto put_p = [&](uint32_t tok, uint32_t lrow, float v) {
    store_f32_cg(my_dst + static_cast<size_t>(tok) * kTileN + lrow, v);
  };

  PRAGMA_UNROLL
  for (uint32_t lm = 0u; lm < 8u; lm++) {
    const uint32_t tok0 = tok_base + 8u * lm + 2u * q;
    const uint32_t tok1 = tok0 + 1u;
    if (tok0 < live) {
      PRAGMA_UNROLL
      for (uint32_t s = 0u; s < 4u; s++) {
        put_p(tok0, r_cta0 + s * 16u, acc[s][lm][0]);
        put_p(tok0, r_cta0 + s * 16u + 8u, acc[s][lm][2]);
      }
    }
    if (tok1 < live) {
      PRAGMA_UNROLL
      for (uint32_t s = 0u; s < 4u; s++) {
        put_p(tok1, r_cta0 + s * 16u, acc[s][lm][1]);
        put_p(tok1, r_cta0 + s * 16u + 8u, acc[s][lm][3]);
      }
    }
  }

  dense_reduce_prefill_bf16_splitk<kTileN, kT, kSplitK>(
      y, bias, split_partials, split_counters, s_splitk_last,
      tile, row_tile, slot_base, live, valid_n, y_stride);
}

template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kSplitK,
    uint32_t kCopies,
    uint32_t kSchedule = 0u>
__global__ void __launch_bounds__(256, 1)
dense_prefill_bf16_shared_kernel(
    const __nv_bfloat16 *x,
    const int32_t *__restrict__ wire,
    const half *__restrict__ dscale,
    const void *__restrict__ g_table,
    const __nv_bfloat16 *__restrict__ bias,
    __nv_bfloat16 *__restrict__ y,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t m,
    uint32_t valid_n,
    uint32_t y_stride) {
  static_assert(Trait::kHasPrefillBf16, "FormatTrait must implement BF16 prefill hooks");
  static_assert(kShapeN % 128u == 0u && kShapeK % 256u == 0u);
  static_assert(kSplitK >= 1u && kSplitK <= (kShapeK / 256u));
  static_assert(kCopies <= 1u, "shared-tile prefill caps dynamic LUT copies to <= 1 (<= 72 KiB SMEM)");
  static_assert(Trait::kWords == 4u * Trait::kUnits + Trait::kTail);

  constexpr uint32_t kT = 256u;
  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;

  constexpr uint32_t kSxBytes = 3u * 32u * 64u * sizeof(uint2);  // 48 KiB
  extern __shared__ __align__(16) uint8_t s_dyn[];
  uint2 (*s_x)[32u * 64u] = reinterpret_cast<uint2 (*)[32u * 64u]>(s_dyn);
  uint8_t *s_table = s_dyn + kSxBytes;
  __shared__ alignas(16) uint4 s_w[2u][2u][8u][32u];
  __shared__ uint32_t s_splitk_last;

  // Static read-only LUT staging may overlap predecessor tail before pdl_wait().
  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
    __syncthreads();
  }

  pdl_wait();

  DENSE_INIT_CTA_COORDS(kShapeN, kShapeK, kT, kSplitK);

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t n_warp = wid & 1u;
  const uint32_t m_warp = wid >> 1;
  const uint32_t s0 = 4u * n_warp;
  const uint32_t mt_base = 8u * m_warp;

  const uint32_t copy_off = dense_table_copy_off<Trait, kCopies>(lane);
  const uint8_t *table_ptr = dense_table_ptr<Trait, kCopies>(g_table, s_table);

  float acc[4u][8u][4] = {};

  const uint32_t kc_lo = (kSplitK == 1u) ? 0u : kc_begin;
  const uint32_t kc_hi = (kSplitK == 1u) ? kKB : kc_end;
  const uint32_t st_begin = (kSplitK == 1u) ? 0u : (8u * kc_begin);
  const uint32_t st_end = (kSplitK == 1u) ? (8u * kKB) : (8u * kc_end);

  dense_stage_k32_bf16_all<kShapeK>(x, slot_base, live, st_begin, s_x[0]);
  dense_stage_k32_bf16_all<kShapeK>(x, slot_base, live, st_begin + 1u, s_x[1]);

  const uint32_t r0 = wid * 16u;
  const uint32_t *rb_wire =
      reinterpret_cast<const uint32_t *>(wire) + static_cast<size_t>(row_tile * kKB) * kChunkWords;
  const half *rb_dscale =
      Trait::kHasDscale ? (dscale + static_cast<size_t>(row_tile * kKB) * 128u) : nullptr;

  auto decode_16k = [&](uint32_t wbuf,
                        uint32_t wslot,
                        const typename Trait::PrefillHdr &hdr,
                        const typename Trait::PrefillQtr &qtr,
                        uint32_t qk,
                        uint32_t ks_in) {
    uint32_t a[4];
    Trait::template decode_k16_bf16<kCopies>(
        qtr, table_ptr, copy_off, lane, hdr, qk, ks_in, a);
    s_w[wbuf][wslot][wid][lane] = make_uint4(a[0], a[1], a[2], a[3]);
  };

  auto mma_16k = [&](uint32_t wbuf,
                     uint32_t ks,
                     const uint2 *sx_cur,
                     bool do_cp,
                     uint32_t issue_st,
                     uint2 *sx_issue) {
    const uint32_t sl = lane ^ (ks << 2);
    const uint2 *sx_ks = sx_cur + mt_base * 64u + ks * 32u + sl;
    const uint4 w0v = s_w[wbuf][ks][s0 + 0u][lane];
    const uint4 w1v = s_w[wbuf][ks][s0 + 1u][lane];
    uint2 xv0 = sx_ks[0];
    uint2 xv1 = sx_ks[64u];
    const uint32_t a0[4] = {w0v.x, w0v.y, w0v.z, w0v.w};
    const uint32_t a1[4] = {w1v.x, w1v.y, w1v.z, w1v.w};
    uint32_t a2[4], a3[4];

    PRAGMA_UNROLL
    for (uint32_t lm = 0u; lm < 8u; lm += 2u) {
      uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
      if (lm + 2u < 8u) {
        nx0 = sx_ks[(lm + 2u) * 64u];
        nx1 = sx_ks[(lm + 3u) * 64u];
      }
      const uint32_t b0[2] = {xv0.x, xv0.y};
      const uint32_t b1[2] = {xv1.x, xv1.y};
      mma_m16n8k16_f32_bf16(a0, b0, acc[0][lm]);
      mma_m16n8k16_f32_bf16(a1, b0, acc[1][lm]);
      if (lm == 0u) {
        const uint4 w2v = s_w[wbuf][ks][s0 + 2u][lane];
        const uint4 w3v = s_w[wbuf][ks][s0 + 3u][lane];
        a2[0] = w2v.x;
        a2[1] = w2v.y;
        a2[2] = w2v.z;
        a2[3] = w2v.w;
        a3[0] = w3v.x;
        a3[1] = w3v.y;
        a3[2] = w3v.z;
        a3[3] = w3v.w;
      }
      // Early cp.async issue & commit during ks==0 hides global X latency under 32+ MMAs.
      if (do_cp && ks == 0u) {
        dense_stage_k32_bf16_one<kShapeK>(x, slot_base, live, issue_st, lm >> 1, sx_issue);
        if (lm == 6u) cp_async_commit();
      }
      mma_m16n8k16_f32_bf16(a0, b1, acc[0][lm + 1u]);
      mma_m16n8k16_f32_bf16(a1, b1, acc[1][lm + 1u]);
      mma_m16n8k16_f32_bf16(a2, b0, acc[2][lm]);
      mma_m16n8k16_f32_bf16(a3, b0, acc[3][lm]);
      mma_m16n8k16_f32_bf16(a2, b1, acc[2][lm + 1u]);
      mma_m16n8k16_f32_bf16(a3, b1, acc[3][lm + 1u]);
      xv0 = nx0;
      xv1 = nx1;
    }
  };

  const uint32_t *init_chunk = rb_wire + static_cast<size_t>(kc_lo) * kChunkWords;
  const half *init_d =
      Trait::kHasDscale ? (rb_dscale + static_cast<size_t>(kc_lo) * 128u) : nullptr;
  typename Trait::PrefillHdr cur_hdr = Trait::hoist_prefill_hdr(init_chunk, init_d, r0, lane);
  typename Trait::PrefillQtr cur_qtr =
      Trait::load_prefill_qtr(init_chunk, init_d, r0, lane, cur_hdr, 0u);
  decode_16k(0u, 0u, cur_hdr, cur_qtr, 0u, 0u);
  decode_16k(0u, 1u, cur_hdr, cur_qtr, 0u, 1u);

  uint32_t x_buf = 0u;
  uint32_t w_buf = 0u;

#pragma unroll 1
  for (uint32_t kc = kc_lo; kc < kc_hi; kc++) {
    const uint32_t *chunk_ptr = rb_wire + static_cast<size_t>(kc) * kChunkWords;
    const half *d_ptr = Trait::kHasDscale ? (rb_dscale + static_cast<size_t>(kc) * 128u) : nullptr;

    constexpr bool kUnrollQk = DenseSharedPrefillSchedule<kKB, kSplitK, kSchedule>::kUnrollQk;
    if constexpr (kUnrollQk) {
      // SM120+ promotes SMEM/loop pointers into uniform registers when every split processes
      // >= 4 256-K chunks (kKB >= 4 * kSplitK), keeping the unrolled qk=0..3 schedule at 0 spills.
      PRAGMA_UNROLL
      for (uint32_t qk = 0u; qk < 4u; qk++) {
        // hk = 0 (K offsets 0..31 of quarter qk)
        {
          const uint32_t st32 = 8u * kc + 2u * qk;
          if (st32 + 1u < st_end) {
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
          __syncthreads();

          const uint32_t buf_use = x_buf;
          x_buf = (x_buf == 2u) ? 0u : (x_buf + 1u);
          const uint32_t issue_st = st32 + 2u;
          const bool do_cp = (issue_st < st_end);
          const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);

          mma_16k(w_buf, 0u, s_x[buf_use], do_cp, issue_st, s_x[issue_buf]);
          decode_16k(w_buf ^ 1u, 0u, cur_hdr, cur_qtr, qk, 2u);
          mma_16k(w_buf, 1u, s_x[buf_use], do_cp, issue_st, s_x[issue_buf]);
          decode_16k(w_buf ^ 1u, 1u, cur_hdr, cur_qtr, qk, 3u);
          w_buf ^= 1u;
        }

        // hk = 1 (K offsets 32..63 of quarter qk)
        {
          const uint32_t st32 = 8u * kc + 2u * qk + 1u;
          if (st32 + 1u < st_end) {
            cp_async_wait<1>();
          } else {
            cp_async_wait<0>();
          }
          __syncthreads();

          const uint32_t buf_use = x_buf;
          x_buf = (x_buf == 2u) ? 0u : (x_buf + 1u);
          const uint32_t issue_st = st32 + 2u;
          const bool do_cp = (issue_st < st_end);
          const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);

          const bool has_next = (st32 + 1u < st_end);
          if (has_next) {
            if (qk < 3u) {
              cur_qtr = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, cur_hdr, qk + 1u);
            } else {
              const uint32_t *n_chunk = rb_wire + static_cast<size_t>(kc + 1u) * kChunkWords;
              const half *n_d =
                  Trait::kHasDscale ? (rb_dscale + static_cast<size_t>(kc + 1u) * 128u) : nullptr;
              cur_hdr = Trait::hoist_prefill_hdr(n_chunk, n_d, r0, lane);
              cur_qtr = Trait::load_prefill_qtr(n_chunk, n_d, r0, lane, cur_hdr, 0u);
            }
          }

          mma_16k(w_buf, 0u, s_x[buf_use], do_cp, issue_st, s_x[issue_buf]);
          if (has_next) {
            decode_16k(w_buf ^ 1u, 0u, cur_hdr, cur_qtr, (qk + 1u) & 3u, 0u);
          }
          mma_16k(w_buf, 1u, s_x[buf_use], do_cp, issue_st, s_x[issue_buf]);
          if (has_next) {
            decode_16k(w_buf ^ 1u, 1u, cur_hdr, cur_qtr, (qk + 1u) & 3u, 1u);
            w_buf ^= 1u;
          }
        }
      }
    } else {
      // On SM80..SM90, and on short splits (kKB < 4 * kSplitK) on SM120+, rolling the 8 x 32-K
      // steps prevents ptxas from hoisting addresses across unrolled MMA bodies and spilling,
      // while dispatching compile-time (qk, ks_in) indices so hdr/qtr stay in registers.
      auto decode_slot = [&](uint32_t wb, uint32_t wslot, uint32_t qk_c, uint32_t ks_in) {
        switch ((qk_c << 2) | ks_in) {
          case 0u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 0u, 0u); break;
          case 1u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 0u, 1u); break;
          case 2u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 0u, 2u); break;
          case 3u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 0u, 3u); break;
          case 4u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 1u, 0u); break;
          case 5u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 1u, 1u); break;
          case 6u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 1u, 2u); break;
          case 7u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 1u, 3u); break;
          case 8u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 2u, 0u); break;
          case 9u:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 2u, 1u); break;
          case 10u: decode_16k(wb, wslot, cur_hdr, cur_qtr, 2u, 2u); break;
          case 11u: decode_16k(wb, wslot, cur_hdr, cur_qtr, 2u, 3u); break;
          case 12u: decode_16k(wb, wslot, cur_hdr, cur_qtr, 3u, 0u); break;
          case 13u: decode_16k(wb, wslot, cur_hdr, cur_qtr, 3u, 1u); break;
          case 14u: decode_16k(wb, wslot, cur_hdr, cur_qtr, 3u, 2u); break;
          default:  decode_16k(wb, wslot, cur_hdr, cur_qtr, 3u, 3u); break;
        }
      };
#pragma unroll 1
      for (uint32_t step = 0u; step < 8u; step++) {
        const uint32_t st32 = 8u * kc + step;
        if (st32 + 1u < st_end) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t buf_use = x_buf;
        x_buf = (x_buf == 2u) ? 0u : (x_buf + 1u);
        const uint32_t issue_st = st32 + 2u;
        const bool do_cp = (issue_st < st_end);
        const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);

        const bool has_next = (st32 + 1u < st_end);
        const uint32_t nstep = (step + 1u) & 7u;
        const uint32_t nqk = nstep >> 1;
        const uint32_t nhk = nstep & 1u;
        if (has_next && nhk == 0u) {
          if (nqk != 0u) {
            cur_qtr = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, cur_hdr, nqk);
          } else {
            const uint32_t *n_chunk = rb_wire + static_cast<size_t>(kc + 1u) * kChunkWords;
            const half *n_d =
                Trait::kHasDscale ? (rb_dscale + static_cast<size_t>(kc + 1u) * 128u) : nullptr;
            cur_hdr = Trait::hoist_prefill_hdr(n_chunk, n_d, r0, lane);
            cur_qtr = Trait::load_prefill_qtr(n_chunk, n_d, r0, lane, cur_hdr, 0u);
          }
        }

        mma_16k(w_buf, 0u, s_x[buf_use], do_cp, issue_st, s_x[issue_buf]);
        if (has_next) {
          decode_slot(w_buf ^ 1u, 0u, nqk, 2u * nhk + 0u);
        }
        mma_16k(w_buf, 1u, s_x[buf_use], do_cp, issue_st, s_x[issue_buf]);
        if (has_next) {
          decode_slot(w_buf ^ 1u, 1u, nqk, 2u * nhk + 1u);
          w_buf ^= 1u;
        }
      }
    }
  }

  if (threadIdx.x == 0u) pdl_launch_dependents();

  if constexpr (kSplitK == 1u) {
    (void)split_partials;
    (void)split_counters;
    (void)s_splitk_last;
    dense_store_prefill_bf16_shared_epilogue(
        y, bias, s_x, acc, row_tile, slot_base, live, valid_n, y_stride);
  } else {
    dense_store_prefill_bf16_shared_splitk_epilogue<kSplitK>(
        y, bias, split_partials, split_counters, s_splitk_last, acc,
        tile, row_tile, split_idx, slot_base, live, valid_n, y_stride);
  }
}

}  // namespace sm120_unified
