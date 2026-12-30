#pragma once

// Format-Agnostic Dense 15-Format GGUF INT8 IMMA Prefill Engine (SM80..SM121 excluding SM10x/SM11x).
//
// Zero edits to any existing csrc/*.cuh header:
//   - Reuses all 15 Trait::PrefillHdr / PrefillQtr / hoist_prefill_hdr / load_prefill_qtr hooks
//     via PrefillI8Trait<Trait> (traits_prefill_i8.cuh).
//   - Reuses dense_store_prefill_bf16_epilogue and dense_store_prefill_bf16_splitk_epilogue
//     from dense_common.cuh verbatim by keeping the exact `uint2 s_x[3][kMT * 128]` SMEM array
//     and overlaying each stage with swizzled x_q (64*kT B), d_a (8*kT B), and optional
//     sum_q (8*kT B) — 80*kT <= 128*kT bytes per stage (compile-time verified).
//   - Zero weight workspace: weights stream straight from the sole resident native-bpw exact_wire
//     copy; activations use adaptive <= 32 MiB M-chunked Q8_1 scratch (graph-pool isolated).
//
// Entry points:
//   - dense_quant_act_q8_kernel<kShapeK, kSumMode>:
//       Dynamic symmetric per-32 INT8 activation quantizer matching ora_vllm format specs int8_serving:g32
//       bit-for-bit on all finite BF16 inputs (scale = fmaxf(amax / 127.0f, 1e-30f), inv = 1/scale,
//       q = rni(x * inv) in [-127, +127]) while preserving NaN and Inf via integer absmax over
//       (bits & 0x7FFFFFFFu). kSumMode: 0 = none, 1 = precomputed float(sum32) for Q4_K/Q5_K,
//       2 = packed int16 (sum_lo16, sum_hi16) for Q2_K. Calls pdl_wait() before any global load or
//       store (closing multi-chunk WAR hazards under PDL).
//   - dense_prefill_i8_kernel<Trait, kShapeN, kShapeK, kTileN, kT, kSplitK, kCopies>:
//       3-stage bank-conflict-free cp.async.ca K=64 INT8 IMMA GEMM (m16n8k32 for 11 group-32
//       formats, 2x m16n8k16 + hoisted FP32 scale fold for 4 group-16 formats) with mt-interleaved
//       FP32 scale folding, LDS.128 d_a/sum_q loads, shared B/d_a loads across both N-strips at
//       tile_n=256, and zero-lmem split-E8M0 fallback for extreme MXFP4 exponents.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "dense_common.cuh"
#include "format_trait.cuh"
#include "traits_prefill_i8.cuh"

namespace sm120_unified {

namespace i8_engine_detail {

CUDA_INLINE void cp_async_8_ca(void *smem_ptr, const void *gmem_ptr, bool pred) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const uint32_t src_bytes = pred ? 8u : 0u;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :: "r"(s_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

CUDA_INLINE void mma_m16n8k32_s32_s8(
    const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int32_t (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

CUDA_INLINE void mma_m16n8k16_s32_s8(
    uint32_t a0, uint32_t a1, uint32_t b0, int32_t (&c)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

CUDA_INLINE int32_t sum_s8x4(uint32_t packed, int32_t acc) {
  int32_t out = acc;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(packed), "r"(0x01010101u), "r"(acc));
  return out;
}

// Hoist per-row MXFP4 split-exponent factors ONCE per group before the unrolled mt loop:
// - kind=0 (normal e in [2, 235] or reserved e == 255): bit-identical fmaf(fp * s_lo, da, acc)
//   (preserves fused accumulation on opposing BF16-max terms even when paired with an e=0 row).
// - kind=1 (tiny e in {0, 1}): s_lo = 2^-64, s_hi = 2^-(64 - e), fmaf((fp * s_lo) * da, s_hi, acc)
//   (exact down to BF16 subnormals without intermediate overflow).
// - kind=2 (huge e in [236, 254]): s_lo = 2^+64, s_hi = 2^(e - 192), scales da first; p==0 -> 0*da.
CUDA_INLINE void mxfp4_hoist_row_scale(
    uint32_t e, float ds, float &s_lo, float &s_hi, uint32_t &kind) {
  if (e >= 2u && e <= 235u) {
    s_lo = ds;
    s_hi = 1.0f;
    kind = 0u;
  } else if (e < 2u) {
    s_lo = __uint_as_float((127u - 64u) << 23);         // 2^-64
    s_hi = __uint_as_float((127u - (64u - e)) << 23);   // 2^-64 (e=0) or 2^-63 (e=1)
    kind = 1u;
  } else if (e == 255u) {
    s_lo = __uint_as_float(0x7FC00000u);
    s_hi = 1.0f;
    kind = 0u;
  } else {
    s_lo = __uint_as_float((127u + 64u) << 23);         // 2^+64
    s_hi = __uint_as_float((e - 65u) << 23);            // 2^(e - 192) in [2^44, 2^62]
    kind = 2u;
  }
}

CUDA_INLINE float fold_mxfp4_hoisted(
    int32_t p, float da, float s_lo, float s_hi, uint32_t kind, float acc) {
  const float fp = static_cast<float>(p);
  if (kind == 0u) {
    return fmaf(fp * s_lo, da, acc);
  }
  if (kind == 1u) {
    return fmaf((fp * s_lo) * da, s_hi, acc);
  }
  return (p == 0) ? (acc + (0.0f * da)) : fmaf(da * s_lo, fp * s_hi, acc);
}

// Stage one K=64 slice of x_q (64*kT B), d_a (8*kT B), and optional sum_q (8*kT B) into
// `s_stage` (`uint2[kMT * 128]`, 128*kT bytes total) with 0-bank-conflict XOR swizzle
// `ts = tok8 ^ (v << 1)` and ONE shared cp_async_commit().
template <uint32_t kShapeK, uint32_t kT, uint32_t kThreads, bool kNeedsSum>
CUDA_INLINE void dense_stage_k64_i8(
    const int8_t *__restrict__ x_q,
    const float *__restrict__ d_a,
    const uint32_t *__restrict__ sum_q,
    uint32_t slot_base,
    uint32_t live,
    uint32_t st,
    uint2 *s_stage) {
  constexpr uint32_t kTotalVecs = kT * 4u;  // 4 x 16B vectors = 64 int8 per token
  constexpr uint32_t kIters = (kTotalVecs + kThreads - 1u) / kThreads;
  constexpr uint32_t kGroupsPerRow = kShapeK / 32u;

  uint8_t *base = reinterpret_cast<uint8_t *>(s_stage);
  uint32_t *s_xq = reinterpret_cast<uint32_t *>(base);
  float2 *s_da = reinterpret_cast<float2 *>(base + kT * 64u);
  uint2 *s_sum = reinterpret_cast<uint2 *>(base + kT * 72u);

  const uint32_t st_col = st * 64u;
  PRAGMA_UNROLL
  for (uint32_t it = 0u; it < kIters; it++) {
    const uint32_t idx = threadIdx.x + it * kThreads;
    if constexpr (kTotalVecs < kIters * kThreads) {
      if (idx >= kTotalVecs) break;
    }
    const uint32_t tok = idx >> 2;
    const uint32_t v = idx & 3u;
    const uint32_t mt = tok >> 3;
    const uint32_t ts = (tok & 7u) ^ (v << 1);
    const bool valid = (tok < live);
    const int8_t *src =
        valid ? (x_q + static_cast<size_t>(slot_base + tok) * kShapeK + st_col + 16u * v) : x_q;
    cp_async_16_ca(&s_xq[mt * 128u + v * 32u + 4u * ts], src, valid);
  }

  if (threadIdx.x < kT) {
    const uint32_t tok = threadIdx.x;
    const bool valid = (tok < live);
    const size_t g_off = static_cast<size_t>(slot_base + tok) * kGroupsPerRow + 2u * st;
    const float *src_da = valid ? (d_a + g_off) : d_a;
    cp_async_8_ca(&s_da[tok], src_da, valid);
    if constexpr (kNeedsSum) {
      const uint32_t *src_sum = valid ? (sum_q + g_off) : sum_q;
      cp_async_8_ca(&s_sum[tok], src_sum, valid);
    }
  }
  cp_async_commit();
}

}  // namespace i8_engine_detail

// =================================================================================================
// 1. Dynamic Per-32 Symmetric INT8 Activation Quantizer (int8_serving:g32 + NaN/Inf safe + sum_q)
// =================================================================================================
// kSumMode: 0 = no sum_q, 1 = float(sum32) for Q4_K/Q5_K, 2 = packed int16 (lo16, hi16) for Q2_K.
template <uint32_t kShapeK, uint32_t kSumMode>
__global__ void __launch_bounds__(256, 4)
dense_quant_act_q8_kernel(
    const __nv_bfloat16 *__restrict__ x,
    int8_t *__restrict__ x_q,
    float *__restrict__ d_a,
    uint32_t *__restrict__ sum_q,
    uint32_t m) {
  static_assert(kShapeK > 0u && kShapeK % 256u == 0u, "kShapeK must be a positive multiple of 256");
  static_assert(kSumMode <= 2u, "kSumMode must be 0, 1, or 2");

  // Mandatory PDL wait BEFORE reading x or overwriting reused M-chunk scratch!
  pdl_wait();
  if (threadIdx.x == 0u) {
    pdl_launch_dependents();
  }

  const uint32_t kc = blockIdx.x;
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.y * 8u + wid;
  if (row >= m) return;

  const uint32_t col = kc * 256u + lane * 8u;
  const uint4 raw = load_v4_coh(
      reinterpret_cast<const uint4 *>(x + static_cast<size_t>(row) * kShapeK + col));
  const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};

  float v[8];
  uint32_t max_bits = 0u;
  PRAGMA_UNROLL
  for (uint32_t i = 0u; i < 4u; i++) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162 *>(&w[i]);
    const float2 f2 = __bfloat1622float2(b2);
    v[2u * i + 0u] = f2.x;
    v[2u * i + 1u] = f2.y;
    max_bits = max(max_bits, __float_as_uint(f2.x) & 0x7FFFFFFFu);
    max_bits = max(max_bits, __float_as_uint(f2.y) & 0x7FFFFFFFu);
  }

  max_bits = max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, 1, 4));
  max_bits = max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, 2, 4));

  const float amax = __uint_as_float(max_bits);
  const bool nonfinite = (max_bits >= 0x7F800000u);
  const float scale = nonfinite ? amax : fmaxf(amax / 127.0f, 1e-30f);
  const float inv_scale = nonfinite ? 0.0f : (1.0f / scale);

  const uint32_t q_lo = i8_detail::pack_s8x4_sym127(
      v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale);
  const uint32_t q_hi = i8_detail::pack_s8x4_sym127(
      v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale);

  *reinterpret_cast<uint2 *>(x_q + static_cast<size_t>(row) * kShapeK + col) =
      make_uint2(q_lo, q_hi);

  const uint32_t q = lane & 3u;
  const uint32_t g_idx = kc * 8u + (lane >> 2);
  const size_t out_g_off = static_cast<size_t>(row) * (kShapeK / 32u) + g_idx;

  if constexpr (kSumMode != 0u) {
    int32_t s8 = i8_engine_detail::sum_s8x4(q_lo, 0);
    s8 = i8_engine_detail::sum_s8x4(q_hi, s8);
    const int32_t s16 = s8 + __shfl_xor_sync(0xffffffffu, s8, 1, 4);
    const int32_t s_hi16 = __shfl_xor_sync(0xffffffffu, s16, 2, 4);
    if (q == 0u) {
      if constexpr (kSumMode == 1u) {
        sum_q[out_g_off] = __float_as_uint(static_cast<float>(s16 + s_hi16));
      } else {
        sum_q[out_g_off] =
            (static_cast<uint32_t>(s16) & 0xFFFFu) | ((static_cast<uint32_t>(s_hi16) & 0xFFFFu) << 16);
      }
    }
  }
  if (q == 0u) {
    d_a[out_g_off] = scale;
  }
}

// =================================================================================================
// 2. Dense 15-Format GGUF INT8 IMMA Prefill Kernel (kTileN in {128, 256}, kT in {16, 32, 64})
// =================================================================================================
struct PrefillI8LaunchHintsBase {
  static constexpr uint32_t kMinBlocks128x64Sm80 = 2u;
  static constexpr uint32_t kMinBlocks128x64Sm120 = 2u;
  static constexpr bool kRollQk256 = false;
  static constexpr bool kRollQk256Pre120 = false;
  static constexpr bool kRollGInSm120 = false;
  static constexpr bool kSplitStrips = false;
};
template <class Trait>
struct PrefillI8LaunchHints : PrefillI8LaunchHintsBase {};
template <>
struct PrefillI8LaunchHints<TraitIQ1M> : PrefillI8LaunchHintsBase {
  static constexpr uint32_t kMinBlocks128x64Sm120 = 1u;
};
template <>
struct PrefillI8LaunchHints<TraitIQ1S> : PrefillI8LaunchHintsBase {
  static constexpr bool kRollGInSm120 = true;
};
template <>
struct PrefillI8LaunchHints<TraitIQ2S> : PrefillI8LaunchHintsBase {
  static constexpr uint32_t kMinBlocks128x64Sm120 = 1u;
};
template <>
struct PrefillI8LaunchHints<TraitIQ2XS> : PrefillI8LaunchHintsBase {
  static constexpr uint32_t kMinBlocks128x64Sm120 = 1u;
  static constexpr bool kRollQk256Pre120 = true;
};
template <>
struct PrefillI8LaunchHints<TraitIQ3XXS> : PrefillI8LaunchHintsBase {
  static constexpr uint32_t kMinBlocks128x64Sm120 = 1u;
};
template <>
struct PrefillI8LaunchHints<TraitQ3K> : PrefillI8LaunchHintsBase {
  static constexpr uint32_t kMinBlocks128x64Sm120 = 1u;
  static constexpr bool kRollQk256 = true;
};
template <>
struct PrefillI8LaunchHints<TraitQ4K> : PrefillI8LaunchHintsBase {
  static constexpr bool kRollQk256Pre120 = true;
};
template <>
struct PrefillI8LaunchHints<TraitQ5K> : PrefillI8LaunchHintsBase {
  static constexpr bool kRollQk256Pre120 = true;
  static constexpr bool kRollGInSm120 = true;
  static constexpr bool kSplitStrips = true;
};
template <>
struct PrefillI8LaunchHints<TraitQ6K> : PrefillI8LaunchHintsBase {
  static constexpr uint32_t kMinBlocks128x64Sm80 = 1u;
  static constexpr uint32_t kMinBlocks128x64Sm120 = 1u;
  static constexpr bool kRollQk256 = true;
};

template <class Trait, uint32_t kTileN, uint32_t kT, bool kHasSplitK>
struct PrefillI8LaunchBounds {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  static constexpr int kMinBlocks =
      (kTileN == 128u)
          ? static_cast<int>(
                (kT == 64u)
                    ? (kHasSplitK ? 1u : PrefillI8LaunchHints<Trait>::kMinBlocks128x64Sm120)
                    : 2u)
          : 1;
  static constexpr int kQkUnroll =
      ((kTileN == 128u && kT == 64u && kMinBlocks == 2) ||
       (kTileN == 128u && kT == 32u && PrefillI8LaunchHints<Trait>::kRollQk256) ||
       (kTileN == 256u && PrefillI8LaunchHints<Trait>::kRollQk256))
          ? 1
          : 4;
  static constexpr int kGInUnroll =
      (kTileN == 128u && kT == 64u && (kHasSplitK || PrefillI8LaunchHints<Trait>::kRollGInSm120))
          ? 1
          : 2;
  static constexpr bool kSplitStrips = PrefillI8LaunchHints<Trait>::kSplitStrips;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
  static constexpr int kMinBlocks =
      (kTileN == 128u)
          ? static_cast<int>(
                (kT == 64u)
                    ? (kHasSplitK ? 1u : PrefillI8LaunchHints<Trait>::kMinBlocks128x64Sm80)
                    : 2u)
          : 1;
  static constexpr int kQkUnroll = 1;
  static constexpr int kGInUnroll = (kT == 64u) ? 1 : 2;
  static constexpr bool kSplitStrips = PrefillI8LaunchHints<Trait>::kSplitStrips;
#else
  static constexpr int kMinBlocks = (kTileN == 128u) ? 2 : 1;
  static constexpr int kQkUnroll =
      (kTileN == 256u &&
       (PrefillI8LaunchHints<Trait>::kRollQk256 || PrefillI8LaunchHints<Trait>::kRollQk256Pre120))
          ? 1
          : 4;
  static constexpr int kGInUnroll = (kTileN == 128u && kT == 64u) ? 1 : 2;
  static constexpr bool kSplitStrips = PrefillI8LaunchHints<Trait>::kSplitStrips;
#endif
};

template <
    class Trait,
    uint32_t kShapeN,
    uint32_t kShapeK,
    uint32_t kTileN,
    uint32_t kT,
    uint32_t kSplitK,
    uint32_t kCopies>
__global__ void __launch_bounds__(
    256,
    PrefillI8LaunchBounds<Trait, kTileN, kT, (kSplitK > 1u)>::kMinBlocks)
dense_prefill_i8_kernel(
    const int8_t *__restrict__ x_q,
    const float *__restrict__ d_a,
    const uint32_t *__restrict__ sum_q,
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
  using I8T = PrefillI8Trait<Trait>;
  static_assert(I8T::kSupported, "PrefillI8Trait<Trait> must be specialized for all 16 GGUF formats");
  static_assert(kShapeN % 128u == 0u && kShapeN % kTileN == 0u && kShapeK % 256u == 0u);
  static_assert(kSplitK >= 1u && kSplitK <= (kShapeK / 256u));
  static_assert(kTileN == 128u || kTileN == 256u);
  static_assert(kT == 16u || kT == 32u || kT == 64u);
  static_assert(Trait::kWords == 4u * Trait::kUnits + Trait::kTail);

  constexpr uint32_t kKB = kShapeK / 256u;
  constexpr uint32_t kThreads = 256u;
  constexpr uint32_t kNStrips = kTileN / 128u;
  constexpr uint32_t kMT = kT / 8u;
  constexpr uint32_t kStages = 3u;
  constexpr uint32_t kChunkWords = Trait::kWords * 128u;
  constexpr bool kNeedsSum = (I8T::kSumMode != 0u);

  extern __shared__ __align__(16) uint8_t s_table[];
  __shared__ alignas(16) uint2 s_x[kStages][kMT * 128u];
  static_assert(kT * 80u <= sizeof(s_x[0]), "INT8 stage overlay must fit inside uint2[kMT * 128]");
  __shared__ uint32_t s_splitk_last;

  if constexpr (Trait::kNeedsTable && kCopies > 0u) {
    Trait::template init_table<kCopies>(g_table, s_table);
    __syncthreads();
  }

  // Mandatory PDL wait BEFORE reading any byte of x_q, d_a, or sum_q.
  pdl_wait();

  DENSE_INIT_CTA_COORDS(kShapeN, kShapeK, kT, kSplitK);

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t q = lane & 3u;
  const uint32_t copy_off = dense_table_copy_off<Trait, kCopies>(lane);
  const uint8_t *table_ptr = dense_table_ptr<Trait, kCopies>(g_table, s_table);

  float acc0[kMT][4] = {};
  float acc1[kNStrips == 2u ? kMT : 1u][4] = {};

  const uint32_t st_begin = (kSplitK == 1u) ? 0u : (4u * kc_begin);
  const uint32_t st_end = (kSplitK == 1u) ? (4u * kKB) : (4u * kc_end);

  i8_engine_detail::dense_stage_k64_i8<kShapeK, kT, kThreads, kNeedsSum>(
      x_q, d_a, sum_q, slot_base, live, st_begin, s_x[0]);
  i8_engine_detail::dense_stage_k64_i8<kShapeK, kT, kThreads, kNeedsSum>(
      x_q, d_a, sum_q, slot_base, live, st_begin + 1u, s_x[1]);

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

  auto fold_g32_one_mt = [&](
      const uint32_t (&a)[4],
      uint32_t b0, uint32_t b1,
      float da0, float da1,
      uint32_t sum_pk0, uint32_t sum_pk1,
      float ds0, float ds1,
      float dm0, float dm1,
      uint32_t m0_lo, uint32_t m0_hi, uint32_t m1_lo, uint32_t m1_hi,
      float (&acc_mt)[4]) {
    int32_t p[4] = {0, 0, 0, 0};
    i8_engine_detail::mma_m16n8k32_s32_s8(a, b0, b1, p);
    if constexpr (I8T::kSumMode == 1u) {
      // Q4_K / Q5_K: FMA-compensated affine difference preserves both exact zero-weight
      // cancellation and near-cancellation accuracy (e.g. ds*p - dm*sum where both exceed 2^24)
      // before multiplying by da (preventing spurious overflow on BF16-max activations).
      const float sum_t0 = __uint_as_float(sum_pk0);
      const float sum_t1 = __uint_as_float(sum_pk1);
      acc_mt[0] = fmaf(fold_affine_f32_ef(ds0, static_cast<float>(p[0]), dm0, sum_t0), da0, acc_mt[0]);
      acc_mt[1] = fmaf(fold_affine_f32_ef(ds0, static_cast<float>(p[1]), dm0, sum_t1), da1, acc_mt[1]);
      acc_mt[2] = fmaf(fold_affine_f32_ef(ds1, static_cast<float>(p[2]), dm1, sum_t0), da0, acc_mt[2]);
      acc_mt[3] = fmaf(fold_affine_f32_ef(ds1, static_cast<float>(p[3]), dm1, sum_t1), da1, acc_mt[3]);
    } else if constexpr (I8T::kSumMode == 2u) {
      // Q2_K: per-16 integer min weights m_lo, m_hi in [0, 15]; |m*s| <= 30,480 and |ms| <= 60,960
      // < 2^24, so FP32 FMA is bit-exact to int32 while fold_affine_f32_ef guards near-cancellation.
      const float fm0_lo = static_cast<float>(m0_lo);
      const float fm0_hi = static_cast<float>(m0_hi);
      const float fm1_lo = static_cast<float>(m1_lo);
      const float fm1_hi = static_cast<float>(m1_hi);
      const float s0_lo = static_cast<float>(static_cast<int32_t>(static_cast<int16_t>(sum_pk0 & 0xFFFFu)));
      const float s0_hi = static_cast<float>(static_cast<int32_t>(static_cast<int16_t>(sum_pk0 >> 16)));
      const float s1_lo = static_cast<float>(static_cast<int32_t>(static_cast<int16_t>(sum_pk1 & 0xFFFFu)));
      const float s1_hi = static_cast<float>(static_cast<int32_t>(static_cast<int16_t>(sum_pk1 >> 16)));
      const float ms0_t0 = fmaf(fm0_hi, s0_hi, fm0_lo * s0_lo);
      const float ms0_t1 = fmaf(fm0_hi, s1_hi, fm0_lo * s1_lo);
      const float ms1_t0 = fmaf(fm1_hi, s0_hi, fm1_lo * s0_lo);
      const float ms1_t1 = fmaf(fm1_hi, s1_hi, fm1_lo * s1_lo);
      acc_mt[0] = fmaf(fold_affine_f32_ef(ds0, static_cast<float>(p[0]), dm0, ms0_t0), da0, acc_mt[0]);
      acc_mt[1] = fmaf(fold_affine_f32_ef(ds0, static_cast<float>(p[1]), dm0, ms0_t1), da1, acc_mt[1]);
      acc_mt[2] = fmaf(fold_affine_f32_ef(ds1, static_cast<float>(p[2]), dm1, ms1_t0), da0, acc_mt[2]);
      acc_mt[3] = fmaf(fold_affine_f32_ef(ds1, static_cast<float>(p[3]), dm1, ms1_t1), da1, acc_mt[3]);
    } else {
      acc_mt[0] = fmaf(static_cast<float>(p[0]) * ds0, da0, acc_mt[0]);
      acc_mt[1] = fmaf(static_cast<float>(p[1]) * ds0, da1, acc_mt[1]);
      acc_mt[2] = fmaf(static_cast<float>(p[2]) * ds1, da0, acc_mt[2]);
      acc_mt[3] = fmaf(static_cast<float>(p[3]) * ds1, da1, acc_mt[3]);
    }
  };

  auto fold_g16_one_mt = [&](
      const uint32_t (&a_lo)[2], const uint32_t (&a_hi)[2],
      uint32_t b0, uint32_t b1,
      float da0, float da1,
      float d0, float d1,
      float sc0_lo, float sc1_lo, float sc0_hi, float sc1_hi,
      float (&acc_mt)[4]) {
    // Combine the two integer-scaled group-16 dots in exact FP32 before multiplying by superblock
    // scale d and da: |p_lo * sc_lo| <= 8.32e6 < 2^23 and |sum| <= 16.65e6 < 2^24 across all 4
    // group-16 formats (Q6_K, IQ2_XS, IQ2_S, IQ1_M), so cancellation is bit-exact with zero IMADs.
    int32_t p[4] = {0, 0, 0, 0};
    i8_engine_detail::mma_m16n8k16_s32_s8(a_lo[0], a_lo[1], b0, p);
    const float t0 = static_cast<float>(p[0]) * sc0_lo;
    const float t1 = static_cast<float>(p[1]) * sc0_lo;
    const float t2 = static_cast<float>(p[2]) * sc1_lo;
    const float t3 = static_cast<float>(p[3]) * sc1_lo;
    p[0] = 0;
    p[1] = 0;
    p[2] = 0;
    p[3] = 0;
    i8_engine_detail::mma_m16n8k16_s32_s8(a_hi[0], a_hi[1], b1, p);
    const float c0 = fmaf(static_cast<float>(p[0]), sc0_hi, t0);
    const float c1 = fmaf(static_cast<float>(p[1]), sc0_hi, t1);
    const float c2 = fmaf(static_cast<float>(p[2]), sc1_hi, t2);
    const float c3 = fmaf(static_cast<float>(p[3]), sc1_hi, t3);
    acc_mt[0] = fmaf(c0 * d0, da0, acc_mt[0]);
    acc_mt[1] = fmaf(c1 * d0, da1, acc_mt[1]);
    acc_mt[2] = fmaf(c2 * d1, da0, acc_mt[2]);
    acc_mt[3] = fmaf(c3 * d1, da1, acc_mt[3]);
  };

  constexpr bool kHasSplitK = (kSplitK > 1u);
  using Bounds = PrefillI8LaunchBounds<Trait, kTileN, kT, kHasSplitK>;

#pragma unroll 1
  for (uint32_t kc = kc_lo; kc < kc_hi; kc++) {
    const uint32_t *chunk_ptr = rb_wire + static_cast<size_t>(kc) * kChunkWords;
    const half *d_ptr = Trait::kHasDscale ? (rb_dscale + static_cast<size_t>(kc) * 128u) : nullptr;
    const typename Trait::PrefillHdr hdr0 = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0, lane);
    typename Trait::PrefillHdr hdr1{};
    if constexpr (kNStrips == 2u) {
      hdr1 = Trait::hoist_prefill_hdr(chunk_ptr, d_ptr, r0 + 16u, lane);
    }

    // Per-arch/format unroll policy from Bounds::kQkUnroll (unrolled 4x where register-safe for
    // constant bit-offset folding; rolled 1x on register-tight 2-CTA/SM80 builds to keep 0 spills).
#pragma unroll (Bounds::kQkUnroll)
    for (uint32_t qk = 0u; qk < 4u; qk++) {
      const uint32_t st = 4u * kc + qk;
      const typename Trait::PrefillQtr qtr0 =
          Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0, lane, hdr0, qk);
      typename Trait::PrefillQtr qtr1{};
      if constexpr (kNStrips == 2u && !Bounds::kSplitStrips) {
        qtr1 = Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0 + 16u, lane, hdr1, qk);
      }

      if (st + 1u < st_end) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const uint32_t buf_use = cur_buf;
      cur_buf = (cur_buf == 2u) ? 0u : (cur_buf + 1u);
      const uint32_t issue_st = st + 2u;
      if (issue_st < st_end) {
        const uint32_t issue_buf = (buf_use == 0u) ? 2u : (buf_use - 1u);
        i8_engine_detail::dense_stage_k64_i8<kShapeK, kT, kThreads, kNeedsSum>(
            x_q, d_a, sum_q, slot_base, live, issue_st, s_x[issue_buf]);
      }

      const uint8_t *stage_base = reinterpret_cast<const uint8_t *>(s_x[buf_use]);
      const uint32_t *s_xq = reinterpret_cast<const uint32_t *>(stage_base);
      const float4 *s_da4 = reinterpret_cast<const float4 *>(stage_base + kT * 64u);
      const uint4 *s_sum4 = reinterpret_cast<const uint4 *>(stage_base + kT * 72u);

#pragma unroll (Bounds::kGInUnroll)
      for (uint32_t g_in = 0u; g_in < 2u; g_in++) {
        const uint32_t v0 = 2u * g_in + 0u;
        const uint32_t v1 = 2u * g_in + 1u;
        const uint32_t off0 = v0 * 32u + (lane ^ (v0 << 3));
        const uint32_t off1 = v1 * 32u + (lane ^ (v1 << 3));

        if constexpr (I8T::kGroup32) {
          uint32_t a0[4], a1[4];
          float ds0 = 0.0f, ds1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
          uint32_t m0_lo = 0u, m0_hi = 0u, m1_lo = 0u, m1_hi = 0u;
          float ds0_b = 0.0f, ds1_b = 0.0f, dm0_b = 0.0f, dm1_b = 0.0f;
          uint32_t m0_lo_b = 0u, m0_hi_b = 0u, m1_lo_b = 0u, m1_hi_b = 0u;
          I8T::template decode_g32_i8<kCopies>(
              qtr0, table_ptr, copy_off, lane, hdr0, qk, g_in,
              a0, ds0, ds1, dm0, dm1, m0_lo, m0_hi, m1_lo, m1_hi);
          if constexpr (kNStrips == 2u && !Bounds::kSplitStrips) {
            I8T::template decode_g32_i8<kCopies>(
                qtr1, table_ptr, copy_off, lane, hdr1, qk, g_in,
                a1, ds0_b, ds1_b, dm0_b, dm1_b, m0_lo_b, m0_hi_b, m1_lo_b, m1_hi_b);
          }

          if constexpr (I8T::kSafeMul3) {
            // Warp-uniform vote guarantees all 32 lanes take the same branch and execute the
            // exact same mma.sync.aligned instruction (strictly PTX MMA-uniform); the cold
            // fallback hoists each row's E8M0 scale once before the unrolled mt loop so
            // acc0/acc1 stay strictly in registers while evaluating each row independently.
            const bool fast_lane =
                (m0_lo >= 2u && m0_lo <= 235u && m1_lo >= 2u && m1_lo <= 235u) &&
                (kNStrips == 1u ||
                 (m0_lo_b >= 2u && m0_lo_b <= 235u && m1_lo_b >= 2u && m1_lo_b <= 235u));
            const bool fast_warp = (__all_sync(0xFFFFFFFFu, fast_lane) != 0);
            if (fast_warp) {
              PRAGMA_UNROLL
              for (uint32_t mt = 0u; mt < kMT; mt++) {
                const uint32_t b0 = s_xq[mt * 128u + off0];
                const uint32_t b1 = s_xq[mt * 128u + off1];
                const float4 da4 = s_da4[4u * mt + q];
                const float da0 = (g_in == 0u) ? da4.x : da4.y;
                const float da1 = (g_in == 0u) ? da4.z : da4.w;
                fold_g32_one_mt(
                    a0, b0, b1, da0, da1, 0u, 0u,
                    ds0, ds1, 0.0f, 0.0f, 0u, 0u, 0u, 0u, acc0[mt]);
                if constexpr (kNStrips == 2u) {
                  fold_g32_one_mt(
                      a1, b0, b1, da0, da1, 0u, 0u,
                      ds0_b, ds1_b, 0.0f, 0.0f, 0u, 0u, 0u, 0u, acc1[mt]);
                }
              }
            } else {
              float s0_lo = 1.0f, s0_hi = 1.0f, s1_lo = 1.0f, s1_hi = 1.0f;
              uint32_t k0 = 0u, k1 = 0u;
              i8_engine_detail::mxfp4_hoist_row_scale(m0_lo, ds0, s0_lo, s0_hi, k0);
              i8_engine_detail::mxfp4_hoist_row_scale(m1_lo, ds1, s1_lo, s1_hi, k1);
              float s0_lo_b = 1.0f, s0_hi_b = 1.0f, s1_lo_b = 1.0f, s1_hi_b = 1.0f;
              uint32_t k0_b = 0u, k1_b = 0u;
              if constexpr (kNStrips == 2u) {
                i8_engine_detail::mxfp4_hoist_row_scale(m0_lo_b, ds0_b, s0_lo_b, s0_hi_b, k0_b);
                i8_engine_detail::mxfp4_hoist_row_scale(m1_lo_b, ds1_b, s1_lo_b, s1_hi_b, k1_b);
              }
              // Keep PRAGMA_UNROLL on mt so acc0/acc1 stay strictly in registers (0 B local mem).
              PRAGMA_UNROLL
              for (uint32_t mt = 0u; mt < kMT; mt++) {
                const uint32_t b0 = s_xq[mt * 128u + off0];
                const uint32_t b1 = s_xq[mt * 128u + off1];
                const float4 da4 = s_da4[4u * mt + q];
                const float da0 = (g_in == 0u) ? da4.x : da4.y;
                const float da1 = (g_in == 0u) ? da4.z : da4.w;
                int32_t p0[4] = {0, 0, 0, 0};
                i8_engine_detail::mma_m16n8k32_s32_s8(a0, b0, b1, p0);
                acc0[mt][0] = i8_engine_detail::fold_mxfp4_hoisted(p0[0], da0, s0_lo, s0_hi, k0, acc0[mt][0]);
                acc0[mt][1] = i8_engine_detail::fold_mxfp4_hoisted(p0[1], da1, s0_lo, s0_hi, k0, acc0[mt][1]);
                acc0[mt][2] = i8_engine_detail::fold_mxfp4_hoisted(p0[2], da0, s1_lo, s1_hi, k1, acc0[mt][2]);
                acc0[mt][3] = i8_engine_detail::fold_mxfp4_hoisted(p0[3], da1, s1_lo, s1_hi, k1, acc0[mt][3]);
                if constexpr (kNStrips == 2u) {
                  int32_t p1[4] = {0, 0, 0, 0};
                  i8_engine_detail::mma_m16n8k32_s32_s8(a1, b0, b1, p1);
                  acc1[mt][0] = i8_engine_detail::fold_mxfp4_hoisted(p1[0], da0, s0_lo_b, s0_hi_b, k0_b, acc1[mt][0]);
                  acc1[mt][1] = i8_engine_detail::fold_mxfp4_hoisted(p1[1], da1, s0_lo_b, s0_hi_b, k0_b, acc1[mt][1]);
                  acc1[mt][2] = i8_engine_detail::fold_mxfp4_hoisted(p1[2], da0, s1_lo_b, s1_hi_b, k1_b, acc1[mt][2]);
                  acc1[mt][3] = i8_engine_detail::fold_mxfp4_hoisted(p1[3], da1, s1_lo_b, s1_hi_b, k1_b, acc1[mt][3]);
                }
              }
            }
          } else if constexpr (kNStrips == 2u && Bounds::kSplitStrips) {
            // Sequential strips on register-heavy traits (Q5_K) avoid overlapping a0/a1 + qtr0/qtr1
            // so sm_80/sm_86 tile_n=256 stays <= 255 regs with 0 spills.
            PRAGMA_UNROLL
            for (uint32_t mt = 0u; mt < kMT; mt++) {
              const uint32_t b0 = s_xq[mt * 128u + off0];
              const uint32_t b1 = s_xq[mt * 128u + off1];
              const uint32_t pair_idx = 4u * mt + q;
              const float4 da4 = s_da4[pair_idx];
              const float da0 = (g_in == 0u) ? da4.x : da4.y;
              const float da1 = (g_in == 0u) ? da4.z : da4.w;
              uint32_t spk0 = 0u, spk1 = 0u;
              if constexpr (kNeedsSum) {
                const uint4 sum4 = s_sum4[pair_idx];
                spk0 = (g_in == 0u) ? sum4.x : sum4.y;
                spk1 = (g_in == 0u) ? sum4.z : sum4.w;
              }
              fold_g32_one_mt(
                  a0, b0, b1, da0, da1, spk0, spk1,
                  ds0, ds1, dm0, dm1, m0_lo, m0_hi, m1_lo, m1_hi, acc0[mt]);
            }
            const typename Trait::PrefillQtr qtr1_s =
                Trait::load_prefill_qtr(chunk_ptr, d_ptr, r0 + 16u, lane, hdr1, qk);
            I8T::template decode_g32_i8<kCopies>(
                qtr1_s, table_ptr, copy_off, lane, hdr1, qk, g_in,
                a1, ds0_b, ds1_b, dm0_b, dm1_b, m0_lo_b, m0_hi_b, m1_lo_b, m1_hi_b);
            PRAGMA_UNROLL
            for (uint32_t mt = 0u; mt < kMT; mt++) {
              const uint32_t b0 = s_xq[mt * 128u + off0];
              const uint32_t b1 = s_xq[mt * 128u + off1];
              const uint32_t pair_idx = 4u * mt + q;
              const float4 da4 = s_da4[pair_idx];
              const float da0 = (g_in == 0u) ? da4.x : da4.y;
              const float da1 = (g_in == 0u) ? da4.z : da4.w;
              uint32_t spk0 = 0u, spk1 = 0u;
              if constexpr (kNeedsSum) {
                const uint4 sum4 = s_sum4[pair_idx];
                spk0 = (g_in == 0u) ? sum4.x : sum4.y;
                spk1 = (g_in == 0u) ? sum4.z : sum4.w;
              }
              fold_g32_one_mt(
                  a1, b0, b1, da0, da1, spk0, spk1,
                  ds0_b, ds1_b, dm0_b, dm1_b, m0_lo_b, m0_hi_b, m1_lo_b, m1_hi_b, acc1[mt]);
            }
          } else {
            PRAGMA_UNROLL
            for (uint32_t mt = 0u; mt < kMT; mt++) {
              const uint32_t b0 = s_xq[mt * 128u + off0];
              const uint32_t b1 = s_xq[mt * 128u + off1];
              const uint32_t pair_idx = 4u * mt + q;
              const float4 da4 = s_da4[pair_idx];
              const float da0 = (g_in == 0u) ? da4.x : da4.y;
              const float da1 = (g_in == 0u) ? da4.z : da4.w;
              uint32_t spk0 = 0u, spk1 = 0u;
              if constexpr (kNeedsSum) {
                const uint4 sum4 = s_sum4[pair_idx];
                spk0 = (g_in == 0u) ? sum4.x : sum4.y;
                spk1 = (g_in == 0u) ? sum4.z : sum4.w;
              }
              fold_g32_one_mt(
                  a0, b0, b1, da0, da1, spk0, spk1,
                  ds0, ds1, dm0, dm1, m0_lo, m0_hi, m1_lo, m1_hi, acc0[mt]);
              if constexpr (kNStrips == 2u) {
                fold_g32_one_mt(
                    a1, b0, b1, da0, da1, spk0, spk1,
                    ds0_b, ds1_b, dm0_b, dm1_b, m0_lo_b, m0_hi_b, m1_lo_b, m1_hi_b, acc1[mt]);
              }
            }
          }
        } else {
          uint32_t a0_lo[2], a0_hi[2], a1_lo[2], a1_hi[2];
          float d0 = 0.0f, d1 = 0.0f, sc0_lo = 0.0f, sc1_lo = 0.0f, sc0_hi = 0.0f, sc1_hi = 0.0f;
          float d0_b = 0.0f, d1_b = 0.0f, sc0_lo_b = 0.0f, sc1_lo_b = 0.0f, sc0_hi_b = 0.0f, sc1_hi_b = 0.0f;
          I8T::template decode_g16_pair_i8<kCopies>(
              qtr0, table_ptr, copy_off, lane, hdr0, qk, g_in,
              a0_lo, a0_hi, d0, d1, sc0_lo, sc1_lo, sc0_hi, sc1_hi);
          if constexpr (kNStrips == 2u) {
            I8T::template decode_g16_pair_i8<kCopies>(
                qtr1, table_ptr, copy_off, lane, hdr1, qk, g_in,
                a1_lo, a1_hi, d0_b, d1_b, sc0_lo_b, sc1_lo_b, sc0_hi_b, sc1_hi_b);
          }

          PRAGMA_UNROLL
          for (uint32_t mt = 0u; mt < kMT; mt++) {
            const uint32_t b0 = s_xq[mt * 128u + off0];
            const uint32_t b1 = s_xq[mt * 128u + off1];
            const float4 da4 = s_da4[4u * mt + q];
            const float da0 = (g_in == 0u) ? da4.x : da4.y;
            const float da1 = (g_in == 0u) ? da4.z : da4.w;
            fold_g16_one_mt(
                a0_lo, a0_hi, b0, b1, da0, da1, d0, d1, sc0_lo, sc1_lo, sc0_hi, sc1_hi, acc0[mt]);
            if constexpr (kNStrips == 2u) {
              fold_g16_one_mt(
                  a1_lo, a1_hi, b0, b1, da0, da1, d0_b, d1_b,
                  sc0_lo_b, sc1_lo_b, sc0_hi_b, sc1_hi_b, acc1[mt]);
            }
          }
        }
      }
    }
  }

  if (threadIdx.x == 0u) {
    pdl_launch_dependents();
  }
  if constexpr (kSplitK == 1u) {
    (void)split_partials;
    (void)split_counters;
    (void)s_splitk_last;
    dense_store_prefill_bf16_epilogue<kTileN, kT>(
        y, bias, s_x, acc0, acc1, row_tile, slot_base, live, valid_n, y_stride);
  } else {
    dense_store_prefill_bf16_splitk_epilogue<kTileN, kT, kSplitK>(
        y, bias, split_partials, split_counters, s_splitk_last,
        acc0, acc1, tile, row_tile, split_idx, slot_base, live, valid_n, y_stride);
  }
}

}  // namespace sm120_unified
