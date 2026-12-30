#pragma once

// Shared CTA-coordinate, LUT-addressing, and BF16/split-K epilogue primitives for dense exact_wire
// prefill engines (dense_engine.cuh and dense_prefill_i8_engine.cuh).
//
// Keeps dense_prefill_i8_engine.cuh decoupled from the BF16 prefill mainloops while leaving shared
// MoE/EXL3 headers (common.cuh, decode_tile.cuh, format_trait.cuh) untouched.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

template <uint32_t kTileN>
struct DensePrefillGeom {
  static_assert(kTileN == 64u || kTileN == 128u || kTileN == 256u);
  static constexpr uint32_t kWarps = (kTileN == 64u) ? 4u : 8u;
  static constexpr uint32_t kThreads = kWarps * 32u;
  static constexpr uint32_t kNStrips = kTileN / (16u * kWarps);
  static_assert(kNStrips == 1u || kNStrips == 2u);
};

// Validate output bounds and compute CTA-uniform tile/K-split coordinates while preserving the
// exact three early-return exits for ptxas register allocation.
// Must be invoked AFTER any LUT staging barrier and pdl_wait() so PDL ordering stays unchanged.
#define DENSE_INIT_CTA_COORDS(kShapeN_, kShapeK_, kT_, kSplitK_)                                   \
  if (valid_n == 0u || valid_n > (kShapeN_) || y_stride < valid_n) {                               \
    if (threadIdx.x == 0u) __trap();                                                               \
    return;                                                                                        \
  }                                                                                                \
  const uint32_t row_tile = blockIdx.x;                                                            \
  const uint32_t split_idx = blockIdx.y;                                                           \
  const uint32_t tile = blockIdx.z;                                                                \
  const uint32_t slot_base = tile * (kT_);                                                         \
  if (slot_base >= m) return;                                                                      \
  const uint32_t live = min((kT_), m - slot_base);                                                 \
  const uint32_t kc_begin = static_cast<uint32_t>(                                                 \
      (static_cast<uint64_t>((kShapeK_) / 256u) * split_idx) / (kSplitK_));                        \
  const uint32_t kc_end = static_cast<uint32_t>(                                                   \
      (static_cast<uint64_t>((kShapeK_) / 256u) * (split_idx + 1u)) / (kSplitK_));                 \
  if (kc_begin >= kc_end) return

template <class Trait, uint32_t kCopies>
CUDA_INLINE uint32_t dense_table_copy_off(uint32_t lane) {
  return Trait::kNeedsTable ? Trait::template table_copy_offset<kCopies>(lane) : 0u;
}

template <class Trait, uint32_t kCopies>
CUDA_INLINE const uint8_t *dense_table_ptr(const void *g_table, const uint8_t *s_table) {
  return Trait::kNeedsTable
             ? ((kCopies == 0u) ? reinterpret_cast<const uint8_t *>(g_table) : s_table)
             : nullptr;
}

template <uint32_t kTileN, uint32_t kT, uint32_t kS0, uint32_t kS1>
CUDA_INLINE void dense_store_prefill_bf16_epilogue(
    __nv_bfloat16 *__restrict__ y,
    const __nv_bfloat16 *__restrict__ bias,
    uint2 (&s_x)[kS0][kS1],
    const float (&acc0)[kT / 8u][4],
    const float (&acc1)[(DensePrefillGeom<kTileN>::kNStrips == 2u) ? (kT / 8u) : 1u][4],
    uint32_t row_tile,
    uint32_t slot_base,
    uint32_t live,
    uint32_t valid_n,
    uint32_t y_stride) {
  using Geom = DensePrefillGeom<kTileN>;
  constexpr uint32_t kThreads = Geom::kThreads;
  constexpr uint32_t kNStrips = Geom::kNStrips;
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kSmemBytes = static_cast<uint32_t>(sizeof(s_x));
  constexpr uint32_t kEpiStride = kTileN + 8u;
  constexpr uint32_t kVecsPerRow = kTileN / 8u;
  constexpr uint32_t kMaxEpiTok =
      static_cast<uint32_t>(kSmemBytes / (kEpiStride * sizeof(__nv_bfloat16)));
  constexpr uint32_t kEpiMT_raw = kMaxEpiTok / 8u;
  constexpr uint32_t kEpiMT =
      (kEpiMT_raw >= kMT) ? kMT
      : ((kEpiMT_raw >= 8u && (kMT % 8u == 0u)) ? 8u
         : ((kEpiMT_raw >= 6u && (kMT % 6u == 0u)) ? 6u
            : ((kEpiMT_raw >= 4u && (kMT % 4u == 0u)) ? 4u
               : ((kEpiMT_raw >= 2u && (kMT % 2u == 0u)) ? 2u : 1u))));
  static_assert(kEpiMT >= 1u && (kMT % kEpiMT == 0u));

  __nv_bfloat16 *s_epi = reinterpret_cast<__nv_bfloat16 *>(s_x);
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t epi_g = (threadIdx.x & 31u) >> 2;
  const uint32_t epi_q = threadIdx.x & 3u;
  const uint32_t r_cta0 = wid * (16u * kNStrips) + epi_g;
  const uint32_t global_row_base = row_tile * kTileN;

  auto load_b = [&](uint32_t r_cta) -> float {
    if (bias == nullptr) return 0.0f;
    const uint32_t row = global_row_base + r_cta;
    if (row >= valid_n) return 0.0f;
    return ActIO<__nv_bfloat16>::to_f32(ActIO<__nv_bfloat16>::load_cg(bias + row));
  };

  const float b00 = load_b(r_cta0);
  const float b01 = load_b(r_cta0 + 8u);
  const float b10 = (kNStrips == 2u) ? load_b(r_cta0 + 16u) : 0.0f;
  const float b11 = (kNStrips == 2u) ? load_b(r_cta0 + 24u) : 0.0f;

  PRAGMA_UNROLL
  for (uint32_t base_mt = 0u; base_mt < kMT; base_mt += kEpiMT) {
    const uint32_t base_tok = 8u * base_mt;
    if (base_tok >= live) break;
    const uint32_t chunk_live = min(8u * kEpiMT, live - base_tok);
    __syncthreads();
    PRAGMA_UNROLL
    for (uint32_t lm = 0u; lm < kEpiMT; lm++) {
      const uint32_t lmt = base_mt + lm;
      const uint32_t lt0 = 8u * lm + 2u * epi_q, lt1 = lt0 + 1u;
      if (lt0 < chunk_live) {
        s_epi[lt0 * kEpiStride + r_cta0] = f32_to_bf16_rn(acc0[lmt][0] + b00);
        s_epi[lt0 * kEpiStride + r_cta0 + 8u] = f32_to_bf16_rn(acc0[lmt][2] + b01);
        if constexpr (kNStrips == 2u) {
          s_epi[lt0 * kEpiStride + r_cta0 + 16u] = f32_to_bf16_rn(acc1[lmt][0] + b10);
          s_epi[lt0 * kEpiStride + r_cta0 + 24u] = f32_to_bf16_rn(acc1[lmt][2] + b11);
        }
      }
      if (lt1 < chunk_live) {
        s_epi[lt1 * kEpiStride + r_cta0] = f32_to_bf16_rn(acc0[lmt][1] + b00);
        s_epi[lt1 * kEpiStride + r_cta0 + 8u] = f32_to_bf16_rn(acc0[lmt][3] + b01);
        if constexpr (kNStrips == 2u) {
          s_epi[lt1 * kEpiStride + r_cta0 + 16u] = f32_to_bf16_rn(acc1[lmt][1] + b10);
          s_epi[lt1 * kEpiStride + r_cta0 + 24u] = f32_to_bf16_rn(acc1[lmt][3] + b11);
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

template <uint32_t kTileN, uint32_t kT, uint32_t kSplitK>
CUDA_INLINE void dense_reduce_prefill_bf16_splitk(
    __nv_bfloat16 *__restrict__ y,
    const __nv_bfloat16 *__restrict__ bias,
    const float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t &s_splitk_last,
    uint32_t tile,
    uint32_t row_tile,
    uint32_t slot_base,
    uint32_t live,
    uint32_t valid_n,
    uint32_t y_stride) {
  using Geom = DensePrefillGeom<kTileN>;
  constexpr uint32_t kThreads = Geom::kThreads;
  constexpr uint32_t kTileElems = kT * kTileN;
  constexpr uint32_t kVecsPerRow = kTileN / 8u;

  if (!splitk_cta_arrive_is_last<kSplitK>(
          split_counters, tile, row_tile, gridDim.x, s_splitk_last)) {
    return;
  }

  const uint32_t global_row_base = row_tile * kTileN;
  const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
  const size_t tile_base = tile_id * kSplitK * kTileElems;
  const uint32_t total_vecs = live * kVecsPerRow;
  for (uint32_t idx = threadIdx.x; idx < total_vecs; idx += kThreads) {
    const uint32_t tok = idx / kVecsPerRow;
    const uint32_t col_v = idx & (kVecsPerRow - 1u);
    const uint32_t c0 = col_v * 8u;
    const uint32_t global_col = global_row_base + c0;
    if (global_col >= valid_n) continue;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    float sum4 = 0.0f, sum5 = 0.0f, sum6 = 0.0f, sum7 = 0.0f;
    const size_t elem_off = static_cast<size_t>(tok) * kTileN + c0;
    PRAGMA_UNROLL
    for (uint32_t s = 0u; s < kSplitK; s++) {
      const float *p = split_partials + tile_base + static_cast<size_t>(s) * kTileElems + elem_off;
      const float4 a = load_f32x4_cg(p);
      const float4 b = load_f32x4_cg(p + 4u);
      sum0 += a.x;
      sum1 += a.y;
      sum2 += a.z;
      sum3 += a.w;
      sum4 += b.x;
      sum5 += b.y;
      sum6 += b.z;
      sum7 += b.w;
    }
    if (bias != nullptr) {
      auto lb = [&](uint32_t col) -> float {
        return ActIO<__nv_bfloat16>::to_f32(ActIO<__nv_bfloat16>::load_cg(bias + col));
      };
      if (global_col + 0u < valid_n) sum0 += lb(global_col + 0u);
      if (global_col + 1u < valid_n) sum1 += lb(global_col + 1u);
      if (global_col + 2u < valid_n) sum2 += lb(global_col + 2u);
      if (global_col + 3u < valid_n) sum3 += lb(global_col + 3u);
      if (global_col + 4u < valid_n) sum4 += lb(global_col + 4u);
      if (global_col + 5u < valid_n) sum5 += lb(global_col + 5u);
      if (global_col + 6u < valid_n) sum6 += lb(global_col + 6u);
      if (global_col + 7u < valid_n) sum7 += lb(global_col + 7u);
    }
    alignas(16) __nv_bfloat16 tmp[8] = {
        f32_to_bf16_rn(sum0), f32_to_bf16_rn(sum1), f32_to_bf16_rn(sum2), f32_to_bf16_rn(sum3),
        f32_to_bf16_rn(sum4), f32_to_bf16_rn(sum5), f32_to_bf16_rn(sum6), f32_to_bf16_rn(sum7),
    };
    store_epi_vec8</*kHasValidN=*/true>(
        y, tmp, slot_base + tok, y_stride, global_col, valid_n);
  }
}

template <uint32_t kTileN, uint32_t kT, uint32_t kSplitK>
CUDA_INLINE void dense_store_prefill_bf16_splitk_epilogue(
    __nv_bfloat16 *__restrict__ y,
    const __nv_bfloat16 *__restrict__ bias,
    float *__restrict__ split_partials,
    uint32_t *__restrict__ split_counters,
    uint32_t &s_splitk_last,
    const float (&acc0)[kT / 8u][4],
    const float (&acc1)[(DensePrefillGeom<kTileN>::kNStrips == 2u) ? (kT / 8u) : 1u][4],
    uint32_t tile,
    uint32_t row_tile,
    uint32_t split_idx,
    uint32_t slot_base,
    uint32_t live,
    uint32_t valid_n,
    uint32_t y_stride) {
  using Geom = DensePrefillGeom<kTileN>;
  constexpr uint32_t kNStrips = Geom::kNStrips;
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kTileElems = kT * kTileN;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t q = lane & 3u;
  const uint32_t r_cta0 = wid * (16u * kNStrips) + g;

  const size_t tile_id = static_cast<size_t>(tile) * gridDim.x + row_tile;
  const size_t tile_base = tile_id * kSplitK * kTileElems;
  float *my_dst = split_partials + tile_base + static_cast<size_t>(split_idx) * kTileElems;

  auto put_p = [&](uint32_t tok, uint32_t lrow, float v) {
    store_f32_cg(my_dst + static_cast<size_t>(tok) * kTileN + lrow, v);
  };

  PRAGMA_UNROLL
  for (uint32_t lmt = 0u; lmt < kMT; lmt++) {
    const uint32_t tok0 = 8u * lmt + 2u * q;
    const uint32_t tok1 = tok0 + 1u;
    if (tok0 < live) {
      put_p(tok0, r_cta0, acc0[lmt][0]);
      put_p(tok0, r_cta0 + 8u, acc0[lmt][2]);
      if constexpr (kNStrips == 2u) {
        put_p(tok0, r_cta0 + 16u, acc1[lmt][0]);
        put_p(tok0, r_cta0 + 24u, acc1[lmt][2]);
      }
    }
    if (tok1 < live) {
      put_p(tok1, r_cta0, acc0[lmt][1]);
      put_p(tok1, r_cta0 + 8u, acc0[lmt][3]);
      if constexpr (kNStrips == 2u) {
        put_p(tok1, r_cta0 + 16u, acc1[lmt][1]);
        put_p(tok1, r_cta0 + 24u, acc1[lmt][3]);
      }
    }
  }

  dense_reduce_prefill_bf16_splitk<kTileN, kT, kSplitK>(
      y, bias, split_partials, split_counters, s_splitk_last,
      tile, row_tile, slot_base, live, valid_n, y_stride);
}

}  // namespace sm120_unified
