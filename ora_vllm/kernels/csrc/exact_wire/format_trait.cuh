#pragma once

// Minimal FormatTrait interface for the unified format-agnostic SM75..SM121 exact_wire engines:
//   - P1 / Option B 2-launch MoE decode (p1_engine.cuh + decode_tile.cuh)
//   - Exact single-rounded BF16 grouped MoE prefill (prefill_bf16_engine.cuh)
//   - Native FP16-MMA EXL3 grouped MoE prefill (prefill_exl3_engine.cuh)
//
// Design rule:
//   - Engines own 100% of routing, work scheduling, split-K, activation prep, SMEM double-buffering,
//     table staging lifecycle, and epilogues.
//   - Each FormatTrait owns ONLY its format's wire geometry, optional LUT table spec, exact FP16
//     decode chunk accumulation (Mode 0 / Mode 2), and prefill decode hooks.
//   - Zero format conditionals (no `if constexpr (kFmt == ...)`) exist anywhere in the engines.
//
// Required members of a concrete FormatTrait (inherit from FormatTraitBase for defaults):
//   1. Wire geometry (drives generic pointer arithmetic):
//        kWords, kUnits, kTail (kWords == 4 * kUnits + kTail), kHasDscale
//   2. Activation prep:
//        kActKOrder (KOrder::kNatural, KOrder::kQuad0213, or KOrder::kExl3)
//        kMaxActExp (default 112; EXL3 uses 113)
//        kMinGroups (0, 8, or 16)
//   3. Optional SMEM / L1 LUT table (default: disabled, 0 B dynamic SMEM):
//        kNeedsTable, kTableEntries, kTableEntryBytes (2=U16, 4=U32, 8=U64)
//        template <uint32_t kCopies> static uint32_t table_copy_offset(uint32_t lane)
//        template <uint32_t kCopies> static void init_table(const void *g_table, uint8_t *s_table)
//   4. P1 / Option B Decode hooks:
//        kSupportsMode2 (true for GGUF, false for EXL3 Mode-0-only traits)
//        struct HdrM0 {};  // optional Mode 0 header/wire hoist before prepare_p1_chunk + __syncthreads()
//        static HdrM0 hoist_hdr_m0(const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane)
//        struct HdrM2 {};  // optional Mode 2 header/wire hoist before prepare_p1_chunk + __syncthreads()
//        static HdrM2 hoist_hdr_m2(const uint32_t *chunk_ptr, const half *d_ptr, uint32_t rl, uint32_t lane)
//        template <uint32_t kCopies, uint32_t kT, class MmaM0>
//        static void accumulate_m0(...)
//        template <uint32_t kCopies, uint32_t kT, class MmaM2>
//        static void accumulate_m2(...)
//   5. Prefill hooks:
//        kHasPrefillBf16 (GGUF BF16 prefill) / kPrefillIsFp16 (EXL3 FP16 prefill)
//   6. EXL3 Hadamard transform hooks (default false = zero cost for GGUF):
//        kHasActTransform, kHasOutTransform, kOutHasHadamard
//        transform_act_256(v, expert, kc, lane, act_aux) -> int (deferred power-of-2 exponent)

#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"

namespace sm120_unified {

enum class KOrder : uint32_t {
  kNatural = 0,   // (0, 1, 2, 3) per 4-weight quad
  kQuad0213 = 1,  // (0, 2, 1, 3) per 4-weight quad (all 5 K-quants)
  kExl3 = 2,      // (0, 4, 1, 5, 2, 6, 3, 7) per 8-half2 K16 slab (EXL3 16x16 trellis tiles)
};

// Replicated SMEM / L1 LUT table for 2-byte (uint16 = 8 x 2-bit ternary) entries (IQ1_S/M, 4 KiB/copy!).
// Supports full 8-weight uint16 lookup (Mode 2) and half 4-weight uint8 lookup (Mode 0 & prefill).
template <uint32_t kEntries, uint32_t kCopies>
struct ReplicatedU16Table {
  static_assert((kEntries & 1u) == 0u);
  static_assert(kCopies == 0u || kCopies == 1u || kCopies == 2u || kCopies == 4u ||
                kCopies == 8u || kCopies == 16u);
  static constexpr uint32_t kEntryBytes = 2u;
  static constexpr uint32_t kBytesPerCopy = kEntries * kEntryBytes;
  static constexpr uint32_t kCopyShift =
      (kCopies <= 1u ? 0u : (kCopies == 2u ? 1u : (kCopies == 4u ? 2u : (kCopies == 8u ? 3u : 4u))));
  static constexpr uint32_t kShift = 1u + kCopyShift;
  static constexpr uint32_t kBytes = (kCopies == 0u) ? 0u : (kEntries << kShift);

  CUDA_INLINE static uint32_t copy_offset(uint32_t lane) {
    return (kCopies <= 1u) ? 0u : (kEntryBytes * (lane & (kCopies - 1u)));
  }

  CUDA_INLINE static void load(const void *__restrict__ g_table, uint8_t *__restrict__ s_table) {
    if constexpr (kCopies == 0u) return;
    if constexpr (kCopies == 1u) {
      // Vectorized 32-bit loads/stores (2 entries/word -> 1024 words = 4-8 insts/thread!).
      const uint32_t *src32 = reinterpret_cast<const uint32_t *>(g_table);
      uint32_t *dst32 = reinterpret_cast<uint32_t *>(s_table);
      for (uint32_t idx = threadIdx.x; idx < (kEntries >> 1); idx += blockDim.x) {
        dst32[idx] = __ldg(src32 + idx);
      }
    } else {
      const uint16_t *src = reinterpret_cast<const uint16_t *>(g_table);
      for (uint32_t idx = threadIdx.x; idx < kEntries * kCopies; idx += blockDim.x) {
        const uint32_t e = idx >> kCopyShift;
        const uint32_t c = idx & (kCopies - 1u);
        *reinterpret_cast<uint16_t *>(s_table + ((e << kShift) | (2u * c))) = __ldg(src + e);
      }
    }
  }

  CUDA_INLINE static uint32_t lookup(
      const uint8_t *__restrict__ table_ptr, uint32_t idx, uint32_t copy_off) {
    const uint32_t off = idx << kShift;
    if constexpr (kCopies == 0u) {
      return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t *>(table_ptr + off)));
    } else {
      return static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(table_ptr + (off | copy_off)));
    }
  }

  // Load 1-byte half (`half_sel` in {0, 1}) of a 2-byte entry (bits [1+kCopyShift..] | [1..kCopyShift] | [0] disjoint!).
  CUDA_INLINE static uint32_t lookup_half(
      const uint8_t *__restrict__ table_ptr, uint32_t idx, uint32_t half_sel, uint32_t copy_off) {
    const uint32_t off = (idx << kShift) | half_sel;
    if constexpr (kCopies == 0u) {
      return static_cast<uint32_t>(__ldg(table_ptr + off));
    } else {
      return static_cast<uint32_t>(table_ptr[off | copy_off]);
    }
  }
};

// Replicated SMEM LUT table (uint32 entries, 4 B/entry per copy; reduces bank conflicts).
// kCopies == 0 bypasses SMEM and reads g_table directly via L1/TEX __ldg (0 SMEM, 0 init loop).
template <uint32_t kEntries, uint32_t kCopies>
struct ReplicatedU32Table {
  static_assert(kCopies == 0u || kCopies == 1u || kCopies == 2u || kCopies == 4u ||
                kCopies == 8u || kCopies == 16u);
  static constexpr uint32_t kEntryBytes = 4u;
  static constexpr uint32_t kBytesPerCopy = kEntries * kEntryBytes;
  static constexpr uint32_t kCopyShift =
      (kCopies <= 1u ? 0u : (kCopies == 2u ? 1u : (kCopies == 4u ? 2u : (kCopies == 8u ? 3u : 4u))));
  static constexpr uint32_t kShift = 2u + kCopyShift;
  static constexpr uint32_t kBytes = (kCopies == 0u) ? 0u : (kEntries << kShift);

  CUDA_INLINE static uint32_t copy_offset(uint32_t lane) {
    return (kCopies <= 1u) ? 0u : (kEntryBytes * (lane & (kCopies - 1u)));
  }

  CUDA_INLINE static void load(const void *__restrict__ g_table, uint8_t *__restrict__ s_table) {
    if constexpr (kCopies == 0u) return;
    const uint32_t *src = reinterpret_cast<const uint32_t *>(g_table);
    for (uint32_t idx = threadIdx.x; idx < kEntries * kCopies; idx += blockDim.x) {
      const uint32_t e = idx >> kCopyShift;
      const uint32_t c = idx & (kCopies - 1u);
      *reinterpret_cast<uint32_t *>(s_table + ((e << kShift) | (4u * c))) = __ldg(src + e);
    }
  }

  CUDA_INLINE static uint32_t lookup(
      const uint8_t *__restrict__ table_ptr, uint32_t idx, uint32_t copy_off) {
    const uint32_t off = idx << kShift;
    if constexpr (kCopies == 0u) {
      return __ldg(reinterpret_cast<const uint32_t *>(table_ptr + off));
    } else {
      return *reinterpret_cast<const uint32_t *>(table_ptr + (off | copy_off));
    }
  }
};

// Replicated SMEM / L1 LUT table for 8-byte (uint2 = 8 x u8) entries (IQ2_XXS/XS/S).
// Supports full 8-weight uint2 lookup (Mode 2) and half 4-weight uint32 lookup (Mode 0 & prefill).
template <uint32_t kEntries, uint32_t kCopies>
struct ReplicatedU64Table {
  static_assert(kCopies == 0u || kCopies == 1u || kCopies == 2u || kCopies == 4u || kCopies == 8u);
  static constexpr uint32_t kEntryBytes = 8u;
  static constexpr uint32_t kBytesPerCopy = kEntries * kEntryBytes;
  static constexpr uint32_t kCopyShift =
      (kCopies <= 1u ? 0u : (kCopies == 2u ? 1u : (kCopies == 4u ? 2u : 3u)));
  static constexpr uint32_t kShift = 3u + kCopyShift;
  static constexpr uint32_t kBytes = (kCopies == 0u) ? 0u : (kEntries << kShift);

  CUDA_INLINE static uint32_t copy_offset(uint32_t lane) {
    return (kCopies <= 1u) ? 0u : (kEntryBytes * (lane & (kCopies - 1u)));
  }

  CUDA_INLINE static void load(const void *__restrict__ g_table, uint8_t *__restrict__ s_table) {
    if constexpr (kCopies == 0u) return;
    const uint2 *src = reinterpret_cast<const uint2 *>(g_table);
    for (uint32_t idx = threadIdx.x; idx < kEntries * kCopies; idx += blockDim.x) {
      const uint32_t e = idx >> kCopyShift;
      const uint32_t c = idx & (kCopies - 1u);
      *reinterpret_cast<uint2 *>(s_table + ((e << kShift) | (8u * c))) = __ldg(src + e);
    }
  }

  CUDA_INLINE static uint2 lookup(
      const uint8_t *__restrict__ table_ptr, uint32_t idx, uint32_t copy_off) {
    const uint32_t off = idx << kShift;
    if constexpr (kCopies == 0u) {
      return __ldg(reinterpret_cast<const uint2 *>(table_ptr + off));
    } else {
      return *reinterpret_cast<const uint2 *>(table_ptr + (off | copy_off));
    }
  }

  // Load 4-byte half (`half_sel` in {0, 1}) of an 8-byte entry (halves Mode 0 LUT load traffic).
  CUDA_INLINE static uint32_t lookup_half(
      const uint8_t *__restrict__ table_ptr, uint32_t idx, uint32_t half_sel, uint32_t copy_off) {
    const uint32_t off = (idx << kShift) | (4u * half_sel);
    if constexpr (kCopies == 0u) {
      return __ldg(reinterpret_cast<const uint32_t *>(table_ptr + off));
    } else {
      return *reinterpret_cast<const uint32_t *>(table_ptr + (off | copy_off));
    }
  }
};

struct FormatTraitBase {
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr int kMaxActExp = 112;
  static constexpr uint32_t kMinGroups = 0u;
  static constexpr bool kNeedsTable = false;
  static constexpr uint32_t kTableEntries = 0u;
  static constexpr uint32_t kTableEntryBytes = 4u;
  static constexpr uint32_t kTableBytesPerCopy = 0u;
  static constexpr bool kHasActTransform = false;
  static constexpr bool kHasOutTransform = false;
  static constexpr bool kSupportsMode2 = true;
  static constexpr bool kOutHasHadamard = false;
  static constexpr bool kPrefillIsFp16 = false;
  static constexpr bool kHasPrefillBf16 = false;

  struct HdrM0 {};
  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *, const half *, uint32_t, uint32_t) {
    return {};
  }

  struct HdrM2 {};
  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *, const half *, uint32_t, uint32_t) {
    return {};
  }

  template <uint32_t kCopies>
  CUDA_INLINE static uint32_t table_copy_offset(uint32_t lane) {
    return (kCopies <= 1u) ? 0u : (kTableEntryBytes * (lane & (kCopies - 1u)));
  }

  template <uint32_t kCopies>
  CUDA_INLINE static void init_table(const void *, uint8_t *) {}

  template <typename ActAuxT>
  CUDA_INLINE static int transform_act_256(float (&)[8], uint32_t, uint32_t, uint32_t, const ActAuxT &) {
    return 0;
  }
};

// Shared Mode 0 / Mode 2 chunk-end FP32 scale fold helpers using range-safe mul3_safe_f32
// (handles both opposite-sign MXFP4 d=2^115 * pow2=2^-14 and same-sign 0 * (d * pw = inf) safely).
// Parameterized on kMT = kT / 8 (1 for decode kT=8; 2/4/8 for exact-FP16 grouped MoE prefill kT=16/32/64).
template <uint32_t kMT>
CUDA_INLINE void fold_scale_m0(
    float d0, float d1, uint32_t q, uint32_t live, const float *s_pow2,
    const float (&p_chunk)[kMT][4], float (&y_acc)[kMT][4]) {
  PRAGMA_UNROLL
  for (uint32_t mt = 0u; mt < kMT; mt++) {
    const uint32_t te = 8u * mt + 2u * q;
    const uint32_t to = te + 1u;
    if (te < live) {
      const float pw = s_pow2[te];
      y_acc[mt][0] += mul3_safe_f32(p_chunk[mt][0], d0, pw);
      y_acc[mt][2] += mul3_safe_f32(p_chunk[mt][2], d1, pw);
    }
    if (to < live) {
      const float pw = s_pow2[to];
      y_acc[mt][1] += mul3_safe_f32(p_chunk[mt][1], d0, pw);
      y_acc[mt][3] += mul3_safe_f32(p_chunk[mt][3], d1, pw);
    }
  }
}

template <uint32_t kMT>
CUDA_INLINE void fma_scale_m0(
    float s0, float s1, const float (&pg)[kMT][4], float (&p_chunk)[kMT][4]) {
  PRAGMA_UNROLL
  for (uint32_t mt = 0u; mt < kMT; mt++) {
    p_chunk[mt][0] = fmaf(s0, pg[mt][0], p_chunk[mt][0]);
    p_chunk[mt][1] = fmaf(s0, pg[mt][1], p_chunk[mt][1]);
    p_chunk[mt][2] = fmaf(s1, pg[mt][2], p_chunk[mt][2]);
    p_chunk[mt][3] = fmaf(s1, pg[mt][3], p_chunk[mt][3]);
  }
}

CUDA_INLINE void fold_scale_m2(
    float d, uint32_t live, const float *s_pow2,
    const float (&p_chunk)[4], float (&y_acc)[4]) {
  y_acc[0] += mul3_safe_f32(p_chunk[0], d, s_pow2[0]);
  if (live > 1u) {
    y_acc[1] += mul3_safe_f32(p_chunk[1], d, s_pow2[1]);
  }
}

// Shared Mode 0 / Mode 2 affine chunk-end fold helpers (eliminates 6x duplication across Q2_K/Q4_K/Q5_K).
// Uses FMA-compensated FP32 product difference fold_affine_f32_ef (full-rate FP32 on SM120, zero FP64 stalls).
template <uint32_t kMT, class MinDotPair>
CUDA_INLINE void fold_affine_m0_pair(
    uint32_t dd0, uint32_t dd1, uint32_t q, uint32_t live, const float *s_pow2,
    const float (&p_chunk)[kMT][4], float (&y_acc)[kMT][4],
    MinDotPair &&md_pair_fn) {
  const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd0 & 0xFFFFu)));
  const float dm0 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd0 >> 16)));
  const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd1 & 0xFFFFu)));
  const float dm1 = __half2float(__ushort_as_half(static_cast<unsigned short>(dd1 >> 16)));
  PRAGMA_UNROLL
  for (uint32_t mt = 0u; mt < kMT; mt++) {
    const uint32_t te = 8u * mt + 2u * q;
    const uint32_t to = te + 1u;
    if (te < live) {
      const float pw = s_pow2[te];
      float md0, md1;
      md_pair_fn(te, md0, md1);
      y_acc[mt][0] = fmaf(fold_affine_f32_ef(d0, p_chunk[mt][0], dm0, md0), pw, y_acc[mt][0]);
      y_acc[mt][2] = fmaf(fold_affine_f32_ef(d1, p_chunk[mt][2], dm1, md1), pw, y_acc[mt][2]);
    }
    if (to < live) {
      const float pw = s_pow2[to];
      float md0, md1;
      md_pair_fn(to, md0, md1);
      y_acc[mt][1] = fmaf(fold_affine_f32_ef(d0, p_chunk[mt][1], dm0, md0), pw, y_acc[mt][1]);
      y_acc[mt][3] = fmaf(fold_affine_f32_ef(d1, p_chunk[mt][3], dm1, md1), pw, y_acc[mt][3]);
    }
  }
}

template <uint32_t kMT, class MinDot0, class MinDot1>
CUDA_INLINE void fold_affine_m0(
    uint32_t dd0, uint32_t dd1, uint32_t q, uint32_t live, const float *s_pow2,
    const float (&p_chunk)[kMT][4], float (&y_acc)[kMT][4],
    MinDot0 &&md0_fn, MinDot1 &&md1_fn) {
  fold_affine_m0_pair<kMT>(
      dd0, dd1, q, live, s_pow2, p_chunk, y_acc,
      [&](uint32_t tok, float &md0, float &md1) {
        md0 = md0_fn(tok);
        md1 = md1_fn(tok);
      });
}

template <class MinDotFn>
CUDA_INLINE void fold_affine_m2(
    uint32_t dd, uint32_t live, const float *s_pow2,
    const float (&p_chunk)[4], float (&y_acc)[4],
    MinDotFn &&md_fn) {
  const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(dd & 0xFFFFu)));
  const float dm = __half2float(__ushort_as_half(static_cast<unsigned short>(dd >> 16)));
  y_acc[0] = fmaf(fold_affine_f32_ef(d, p_chunk[0], dm, md_fn(0u)), s_pow2[0], y_acc[0]);
  if (live > 1u) {
    y_acc[1] = fmaf(fold_affine_f32_ef(d, p_chunk[1], dm, md_fn(1u)), s_pow2[1], y_acc[1]);
  }
}

}  // namespace sm120_unified
