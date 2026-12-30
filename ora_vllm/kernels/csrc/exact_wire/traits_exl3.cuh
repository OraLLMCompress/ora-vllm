#pragma once

// Unified EXL3 FormatTrait supporting all 11 ora_vllm format specs procedural rates:
//   - Integer rates K in {1, 2, 3, 4, 5, 6, 7, 8} (kK2 = 2K in {2, 4, 6, 8, 10, 12, 14, 16})
//     across all 3 procedural codebooks: 1 = 3inst, 2 = mcg, 3 = mul1
//   - Fractional half-K (frac_k) rates K in {1.5, 2.5, 3.5} (kK2 in {3, 5, 7}), mul1 (3) only
//   - Unsupported rates (e.g. 4.5..7.5), fractional non-mul1, and unknown codebook IDs are
//     rejected at compile time via static_assert.
//
// Wire layout (strip-major, 100% native bpw parity, unrotated MSB-first uint32 rings):
//   int32 (E, N/128, K/256, 128 * 4 * kK2)
//   inner (rb, kc) chunk: uint32[strip=0..7][ks=0..15][word=0..4*kK2-1]
//
// One shared quarter loader + bit-stream extractor serves both Mode 0 decode and FP16 prefill
// across SM80..SM121 (and SM75 for FP16 MMA; zero SM10x tensor-core/TMA/clusters, zero LUT SMEM, zero
// external <humming/...> header includes).

#include <cuda_fp16.h>
#include <cstdint>

#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

// Self-contained procedural QTIP/EXL3 pair state decoder (two 16-bit trellis states -> packed half2).
// Bit-exact with humming::qtip_procedural_state_decode2 for codebooks 1 (3inst), 2 (mcg), 3 (mul1).
template <uint32_t kCodebook>
CUDA_INLINE uint32_t exl3_procedural_state_decode2(uint32_t s0, uint32_t s1) {
  static_assert(kCodebook >= 1u && kCodebook <= 3u,
                "exl3_procedural_state_decode2 supports procedural codebooks 1=3inst, 2=mcg, 3=mul1");
  if constexpr (kCodebook == 3u) {  // mul1
    const uint32_t sum0 = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t sum1 = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const __half2 h = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(sum0)),
        __ushort_as_half(static_cast<unsigned short>(sum1)));
    const __half2 k_inv = __half2half2(__ushort_as_half(static_cast<unsigned short>(0x1EEEu)));   // 1/147.7
    const __half2 k_bias = __half2half2(__ushort_as_half(static_cast<unsigned short>(0xC931u)));  // -10.39
    const __half2 r = __hfma2(h, k_inv, k_bias);
    return *reinterpret_cast<const uint32_t *>(&r);
  } else {  // 1=3inst, 2=mcg
    uint32_t x0 = (kCodebook == 1u) ? (s0 * 89226354u + 64248484u) : (s0 * 0xCBAC1FEDu);
    uint32_t x1 = (kCodebook == 1u) ? (s1 * 89226354u + 64248484u) : (s1 * 0xCBAC1FEDu);
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    const __half2 h0 = *reinterpret_cast<const __half2 *>(&x0);
    const __half2 h1 = *reinterpret_cast<const __half2 *>(&x1);
    const __half2 r = __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
    return *reinterpret_cast<const uint32_t *>(&r);
  }
}

template <uint32_t kK2, uint32_t kCodebook>
struct TraitEXL3 : FormatTraitBase {
  static_assert(
      (((kK2 & 1u) == 0u) && kK2 >= 2u && kK2 <= 16u) || kK2 == 3u || kK2 == 5u || kK2 == 7u,
      "TraitEXL3: unsupported rate kK2 (supported: integer 1..8 -> kK2 in {2,4,6,8,10,12,14,16}, "
      "fractional 1.5/2.5/3.5 -> kK2 in {3,5,7})");
  static_assert(
      kCodebook >= 1u && kCodebook <= 3u,
      "TraitEXL3: supported codebooks are 1=3inst, 2=mcg, 3=mul1");
  static_assert(
      ((kK2 & 1u) == 0u) || (kCodebook == 3u),
      "TraitEXL3: fractional half-K rates (1.5, 2.5, 3.5) require codebook 3 (mul1)");

  static constexpr uint32_t kRateX2 = kK2;
  static constexpr uint32_t kCodebookId = kCodebook;

  // FormatTrait wire geometry (matches kChunkWords == kWords * 128 == 512 * kK2).
  static constexpr uint32_t kWords = 4u * kK2;
  static constexpr uint32_t kUnits = kK2;
  static constexpr uint32_t kTail = 0u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kExl3;
  static constexpr int kMaxActExp = 113;
  static constexpr uint32_t kMinGroups = 0u;
  static constexpr bool kNeedsTable = false;
  static constexpr bool kHasActTransform = true;
  static constexpr bool kHasOutTransform = true;
  static constexpr bool kSupportsMode2 = false;
  static constexpr bool kOutHasHadamard = true;
  static constexpr bool kPrefillIsFp16 = true;
  static constexpr bool kHasPrefillBf16 = false;

  // Unified unrotated bit-stream ring geometry (closed-form S(i) = ((i + 1) * kK2) >> 1).
  static constexpr uint32_t kTileWords = 4u * kK2;
  static constexpr uint32_t kRingBits = 128u * kK2;
  static constexpr uint32_t kA = kK2 >> 1;
  static constexpr uint32_t kSpan = 4u * kK2 - kA + 16u;
  static constexpr uint32_t kStep = (kK2 + 1u) >> 1;
  static_assert(kStep <= 8u, "Pair window span 16 + kStep must fit in 32 bits");

  static constexpr uint32_t calc_lw() {
    uint32_t max_end = 0u;
    for (uint32_t l = 0u; l < 32u; l++) {
      const uint32_t f = (4u * l * kK2 + kA + kRingBits - 16u) % kRingBits;
      const uint32_t end_bit = (f & 31u) + kSpan;
      if (end_bit > max_end) max_end = end_bit;
    }
    return (max_end + 31u) / 32u;
  }
  static constexpr uint32_t kLW = calc_lw();
  static_assert(kLW == 2u || kLW == 3u, "Supported EXL3 rates require 2 or 3 lane words");

  // K64 quarter (4 consecutive 16x16 tiles = 16 * kK2 contiguous uint32 words).
  static constexpr uint32_t kQtrWords = 16u * kK2;
  static constexpr uint32_t kQtrRegs = (kQtrWords + 31u) / 32u;

  struct Qtr {
    uint32_t w[kQtrRegs];
  };

  struct HdrM0 {
    uint32_t q0_w[(kK2 <= 8u) ? kQtrRegs : 1u];
  };

  // Input-side transform on 256 K activations (two 128-element Hadamard blocks across warp lanes 0..15 / 16..31).
  // Numerical dynamic-range contract:
  //   - Uniform / near-uniform finite rows across [2^-120, 2^126] (including |su| > 1 up to |x * su| <= 2^130
  //     and sv == 0) remain finite and accurate via pre-multiplication 2^-10 scaling, deferred guard exponents,
  //     per-token 2^-40 hi_mask accumulation, and mul3_safe_f32 output restoration.
  //   - Rows mixing cancelling +-2^126 chunks with O(1) or 2^-130 chunks separated by >100 binary orders of
  //     magnitude exceed single-scale FP16/FP32 dynamic range (small chunks underflow under hi_mask harmonization).
  // Returns deferred power-of-2 exponent (+10 when the 256-K chunk pre-scaled by 2^-10 to prevent overflow).
  CUDA_INLINE static int transform_act_256(
      float (&v)[8], uint32_t expert, uint32_t kc, uint32_t lane, const Exl3ActAux &act_aux) {
    if (act_aux.su == nullptr) return 0;
    const half *su_ptr =
        act_aux.su + static_cast<size_t>(expert) * act_aux.stride + kc * 256u + 8u * lane;
    const uint4 raw = load_v4_coh(reinterpret_cast<const uint4 *>(su_ptr));
    const uint32_t sw[4] = {raw.x, raw.y, raw.z, raw.w};
    float su_f[8];
    PRAGMA_UNROLL
    for (uint32_t j = 0u; j < 4u; j++) {
      const float2 s = __half22float2(*reinterpret_cast<const __half2 *>(&sw[j]));
      su_f[2u * j] = s.x;
      su_f[2u * j + 1u] = s.y;
    }
    // Check raw |x| and |su| across all 32 lanes BEFORE x * su so |su| > 1 (e.g. x=2^126, su=4)
    // cannot overflow to Inf prior to the FWHT guard (avoiding Inf * 0 = NaN when sv == 0).
    float xmax = amax8(v);
    float smax = amax8(su_f);
    PRAGMA_UNROLL
    for (uint32_t sh = 1u; sh < 32u; sh <<= 1) {
      xmax = fmaxf(xmax, __shfl_xor_sync(0xffffffffu, xmax, sh));
      smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, sh));
    }
    const bool pre_down =
        isfinite(xmax) && isfinite(smax) && ((xmax > 1e33f) || (xmax * smax > 1e35f));
    if (pre_down) {
      constexpr float kDown = 9.765625e-4f;  // exact 2^-10
      PRAGMA_UNROLL
      for (uint32_t i = 0u; i < 8u; i++) v[i] *= kDown;
    }
    PRAGMA_UNROLL
    for (uint32_t i = 0u; i < 8u; i++) v[i] *= su_f[i];
    return fwht128_8x16_ex(v, lane, pre_down) ? 10 : 0;
  }

  // Coalesced full-warp 128B loader for one K64 quarter (4 tiles) of strip r0 >> 4.
  CUDA_INLINE static Qtr load_qtr(
      const uint32_t *__restrict__ chunk_ptr, uint32_t r0, uint32_t lane, uint32_t qk) {
    const uint32_t *qp = chunk_ptr + ((r0 >> 4) * 4u + qk) * kQtrWords;
    Qtr qtr;
    PRAGMA_UNROLL
    for (uint32_t c = 0u; c < kQtrRegs; c++) {
      const uint32_t idx = c * 32u + lane;
      if constexpr (kQtrWords % 32u == 0u) {
        qtr.w[c] = ld_nc_na_u32(qp + idx);
      } else {
        if (c + 1u < kQtrRegs) {
          qtr.w[c] = ld_nc_na_u32(qp + idx);
        } else {
          qtr.w[c] = (idx < kQtrWords) ? ld_nc_na_u32(qp + idx) : 0u;
        }
      }
    }
    return qtr;
  }

  // Compile-time register-range shuffle+select from qtr.w[] (100% pure registers, 0 STL/LDL).
  template <uint32_t kRMin, uint32_t kRMax>
  CUDA_INLINE static uint32_t fetch_qtr_word(const uint32_t (&qw)[kQtrRegs], uint32_t q_idx) {
    const uint32_t src_lane = q_idx & 31u;
    if constexpr (kRMin == kRMax) {
      return __shfl_sync(0xffffffffu, qw[kRMin], src_lane);
    } else if constexpr (kRMax == kRMin + 1u) {
      const uint32_t r0 = __shfl_sync(0xffffffffu, qw[kRMin], src_lane);
      const uint32_t r1 = __shfl_sync(0xffffffffu, qw[kRMin + 1u], src_lane);
      return ((q_idx >> 5) == kRMin) ? r0 : r1;
    } else {
      static_assert(kRMax == kRMin + 2u, "Tile spans at most 3 quarter registers");
      const uint32_t r0 = __shfl_sync(0xffffffffu, qw[kRMin], src_lane);
      const uint32_t r1 = __shfl_sync(0xffffffffu, qw[kRMin + 1u], src_lane);
      const uint32_t r2 = __shfl_sync(0xffffffffu, qw[kRMin + 2u], src_lane);
      const uint32_t sr = q_idx >> 5;
      return (sr == kRMin) ? r0 : ((sr == kRMin + 1u) ? r1 : r2);
    }
  }

  // Unified bit-exact 16x16 tile decoder -> MMA operand A {res[0], res[2], res[1], res[3]}.
  template <uint32_t kKsIn>
  CUDA_INLINE static void decode_k16_f16_static(
      const Qtr &qtr, uint32_t lane, uint32_t (&a)[4]) {
    static_assert(kKsIn < 4u);
    constexpr uint32_t kTileBase = kKsIn * kTileWords;
    constexpr uint32_t kRMin = kTileBase >> 5;
    constexpr uint32_t kRMax = (kTileBase + kTileWords - 1u) >> 5;

    const uint32_t raw_first = 4u * lane * kK2 + kA + kRingBits - 16u;
    const uint32_t first = (raw_first >= kRingBits) ? (raw_first - kRingBits) : raw_first;
    const uint32_t word0 = first >> 5;
    const uint32_t off0 = first & 31u;

    const uint32_t w0 = fetch_qtr_word<kRMin, kRMax>(qtr.w, kTileBase + word0);
    uint32_t wi1 = word0 + 1u;
    if (wi1 >= kTileWords) wi1 -= kTileWords;
    const uint32_t w1 = fetch_qtr_word<kRMin, kRMax>(qtr.w, kTileBase + wi1);
    uint32_t w2 = 0u;
    if constexpr (kLW == 3u) {
      uint32_t wi2 = word0 + 2u;
      if (wi2 >= kTileWords) wi2 -= kTileWords;
      w2 = fetch_qtr_word<kRMin, kRMax>(qtr.w, kTileBase + wi2);
    }

    uint32_t res[4];
    PRAGMA_UNROLL
    for (uint32_t t = 0u; t < 4u; t++) {
      const uint32_t bit0 = off0 + t * kK2;
      const uint32_t wi = bit0 >> 5;
      uint32_t hi, lo;
      if constexpr (kLW == 2u) {
        hi = (wi == 0u) ? w0 : w1;
        lo = (wi == 0u) ? w1 : 0u;
      } else {
        hi = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : w2);
        lo = (wi == 0u) ? w1 : ((wi == 1u) ? w2 : 0u);
      }
      const uint32_t pair32 = __funnelshift_l(lo, hi, bit0 & 31u);
      const uint32_t s0 = pair32 >> 16;
      const uint32_t s1 = (pair32 >> (16u - kStep)) & 0xFFFFu;
      res[t] = exl3_procedural_state_decode2<kCodebook>(s0, s1);
    }
    a[0] = res[0];
    a[1] = res[2];
    a[2] = res[1];
    a[3] = res[3];
  }

  CUDA_INLINE static void decode_k16_f16(
      const Qtr &qtr, uint32_t lane, uint32_t ks_in, uint32_t (&a)[4]) {
    if (ks_in == 0u) {
      decode_k16_f16_static<0u>(qtr, lane, a);
    } else if (ks_in == 1u) {
      decode_k16_f16_static<1u>(qtr, lane, a);
    } else if (ks_in == 2u) {
      decode_k16_f16_static<2u>(qtr, lane, a);
    } else {
      decode_k16_f16_static<3u>(qtr, lane, a);
    }
  }

  // Hoist quarter 0 before prepare_p1_chunk + __syncthreads() for kK2 <= 8 (overlaps HBM LDG with FWHT).
  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *__restrict__ chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    HdrM0 hdr{};
    if constexpr (kK2 <= 8u) {
      const Qtr q0 = load_qtr(chunk_ptr, r0, lane, 0u);
      PRAGMA_UNROLL
      for (uint32_t c = 0u; c < kQtrRegs; c++) hdr.q0_w[c] = q0.w[c];
    }
    return hdr;
  }

  // Mode 0 decode 256-K chunk accumulation with exact per-chunk power-of-2 activation scale restoration
  // and deferred 2^-40 extreme-row scale tracking (`hi_mask`, bit `2*mt + {0,1}` per lane-owned token).
  // Whenever any K-chunk of a token has `s_pow2 > 2^85`, that token's accumulator transitions to 2^-40
  // scaling across K-chunks, split-K reduction, and output `fwht128_4x32_apply_sv` so `|sv| < 1` cancels
  // the deferred 2^+40 restore before FP32 overflow and opposing large chunks cancel without Inf-Inf=NaN.
  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *__restrict__ chunk_ptr,
      const half *,
      const uint8_t *,
      uint32_t,
      uint32_t r0,
      uint32_t lane,
      uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1],
      const float *__restrict__ s_pow2,
      MmaM0 &&mma,
      float (&y_acc)[kT / 8u][4],
      uint32_t &hi_mask) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t q = lane & 3u;
    float p_chunk[kMT][4] = {};

    Qtr q_cur;
    if constexpr (kK2 <= 8u) {
      PRAGMA_UNROLL
      for (uint32_t c = 0u; c < kQtrRegs; c++) q_cur.w[c] = hdr.q0_w[c];
    } else {
      q_cur = load_qtr(chunk_ptr, r0, lane, 0u);
    }

    // Rolled AHEAD=1 quarter prefetch ring: overlaps HBM latency of quarter (qk+1) with decode+MMA
    // of quarter qk while capping live quarter registers so odd fractional rates (K2.5/K3.5) and K3
    // hit the 80-reg (3 CTAs/SM) budget with zero spills.
    constexpr bool kPrefetchQtr = (kK2 <= 6u || kK2 == 8u);
    auto run_qtr = [&](uint32_t qk) {
      Qtr q_nxt{};
      if constexpr (kPrefetchQtr) {
        if (qk + 1u < 4u) q_nxt = load_qtr(chunk_ptr, r0, lane, qk + 1u);
      }
      uint32_t a[4];
      decode_k16_f16_static<0u>(q_cur, lane, a);
      mma(a, 4u * qk + 0u, p_chunk);
      decode_k16_f16_static<1u>(q_cur, lane, a);
      mma(a, 4u * qk + 1u, p_chunk);
      decode_k16_f16_static<2u>(q_cur, lane, a);
      mma(a, 4u * qk + 2u, p_chunk);
      decode_k16_f16_static<3u>(q_cur, lane, a);
      mma(a, 4u * qk + 3u, p_chunk);
      if (qk + 1u < 4u) {
        if constexpr (kPrefetchQtr) {
          q_cur = q_nxt;
        } else {
          q_cur = load_qtr(chunk_ptr, r0, lane, qk + 1u);
        }
      }
    };

    if constexpr (kT >= 64u || (kK2 & 1u) != 0u || kK2 == 6u) {
#pragma unroll 1
      for (uint32_t qk = 0u; qk < 4u; qk++) run_qtr(qk);
    } else {
      PRAGMA_UNROLL
      for (uint32_t qk = 0u; qk < 4u; qk++) run_qtr(qk);
    }

    // Restore exact power-of-2 activation guard scale s_pow2[tok] for this 256-K chunk,
    // deferring 2^40 into hi_mask whenever s_pow2[tok] > 2^85 so FP32 accumulators never overflow.
    constexpr float kHiThresh = 38685626227668133590597632.0f;  // exact 2^+85
    constexpr float kHiDown = 1.0f / 1099511627776.0f;          // exact 2^-40
    PRAGMA_UNROLL
    for (uint32_t mt = 0u; mt < kMT; mt++) {
      const uint32_t te = 8u * mt + 2u * q;
      const uint32_t to = te + 1u;
      if (te < live) {
        float pw = s_pow2[te];
        const uint32_t bit_e = 1u << (2u * mt);
        if ((hi_mask & bit_e) == 0u && pw > kHiThresh) {
          y_acc[mt][0] *= kHiDown;
          y_acc[mt][2] *= kHiDown;
          hi_mask |= bit_e;
        }
        if ((hi_mask & bit_e) != 0u) pw *= kHiDown;
        y_acc[mt][0] = fmaf(p_chunk[mt][0], pw, y_acc[mt][0]);
        y_acc[mt][2] = fmaf(p_chunk[mt][2], pw, y_acc[mt][2]);
      }
      if (to < live) {
        float pw = s_pow2[to];
        const uint32_t bit_o = 1u << (2u * mt + 1u);
        if ((hi_mask & bit_o) == 0u && pw > kHiThresh) {
          y_acc[mt][1] *= kHiDown;
          y_acc[mt][3] *= kHiDown;
          hi_mask |= bit_o;
        }
        if ((hi_mask & bit_o) != 0u) pw *= kHiDown;
        y_acc[mt][1] = fmaf(p_chunk[mt][1], pw, y_acc[mt][1]);
        y_acc[mt][3] = fmaf(p_chunk[mt][3], pw, y_acc[mt][3]);
      }
    }
  }
};

}  // namespace sm120_unified
