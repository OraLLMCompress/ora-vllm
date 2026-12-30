#pragma once

// 4-Bit Codebook & MXFP4 Family FormatTraits for the unified SM75..SM121 exact_wire Decode + BF16 Prefill engines.
// Complete family (all 3 formats, 100% native GGUF bpw parity, 0 B overhead, 0 SMEM LUT tables):
//   - TraitIQ4NL (144 B / 256w = 4.5000 bpw — 8x18B blocks: Unit 0 = 8xFP16 d, Units 1..8 = qs[128B])
//   - TraitIQ4XS (136 B / 256w = 4.2500 bpw — Units 0..7 = qs[128B], Tail 32..33 = d|scales_h, scales_l)
//   - TraitMXFP4 (136 B / 256w = 4.2500 bpw — 8x17B blocks: Units 0..7 = qs[128B], Tail 32..33 = 8xE8M0)
//
// Inlines the same 16-entry byte LUT structure as humming/datatype/dequant_lut.cuh::byte_lut16x8
// so exact_wire/csrc/ stays self-contained outside humming/include/.
// All 3 decode directly into KOrder::kNatural order with ZERO warp shuffles in Mode 0!

#include <cuda_fp16.h>
#include <cstdint>


#include "common.cuh"
#include "format_trait.cuh"

namespace sm120_unified {

namespace iq4_detail {

// 16-entry byte LUT over 8 nibbles of `q` (same structure as humming/datatype/dequant_lut.cuh::byte_lut16x8,
// inlined here to stay clean under -std=c++17 without modifying humming/include/).
CUDA_INLINE void byte_lut16x8(
    uint32_t q, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t &out_lo, uint32_t &out_hi) {
  const uint32_t mux = 0x32103210u | ((q & 0x88888888u) >> 1);
  uint32_t lo = __byte_perm(t0, t1, q);
  uint32_t hi = __byte_perm(t2, t3, q);
  out_lo = __byte_perm(lo, hi, mux);
  lo = __byte_perm(t0, t1, q >> 16);
  hi = __byte_perm(t2, t3, q >> 16);
  out_hi = __byte_perm(lo, hi, mux >> 16);
}

// Decode 8 IQ4_NL/IQ4_XS nibbles from `q_word` (low nibs = [0..3], high nibs = [16..19]) into
// 4 natural-order FP16x2 pairs: lo0={e0,e1}, lo1={e2,e3}, hi0={e16,e17}, hi1={e18,e19}.
// Biased bytes (kvalues_iq4nl[i] + 128) for {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}.
CUDA_INLINE void decode_iq4_natural_8(
    uint32_t q_word, uint32_t &lo0, uint32_t &lo1, uint32_t &hi0, uint32_t &hi1) {
  constexpr uint32_t B0 = 0x3F2D1801u;  // {1, 24, 45, 63}
  constexpr uint32_t B1 = 0x766A5D4Fu;  // {79, 93, 106, 118}
  constexpr uint32_t B2 = 0xA6998D81u;  // {129, 141, 153, 166}
  constexpr uint32_t B3 = 0xF1D9C5B5u;  // {181, 197, 217, 241}
  uint32_t tb0 = 0u, tb1 = 0u;
  byte_lut16x8(q_word, B0, B1, B2, B3, tb0, tb1);
  const uint32_t lo_b = __byte_perm(tb0, tb1, 0x6420u);  // [b0, b1, b2, b3]
  const uint32_t hi_b = __byte_perm(tb0, tb1, 0x7531u);  // [b16, b17, b18, b19]
  constexpr uint32_t MAG = 0x64646464u;
  constexpr uint32_t BIAS = 0x64806480u;  // (1152.0, 1152.0) fp16x2
  const __half2 kb = q4k_f16::as_h2(BIAS);
  lo0 = q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(__byte_perm(lo_b, MAG, 0x4140u)), kb));
  lo1 = q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(__byte_perm(lo_b, MAG, 0x4342u)), kb));
  hi0 = q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(__byte_perm(hi_b, MAG, 0x4140u)), kb));
  hi1 = q4k_f16::as_u32(__hsub2(q4k_f16::as_h2(__byte_perm(hi_b, MAG, 0x4342u)), kb));
}

// Decode 8 MXFP4 E2M1 nibbles from `q_word` into 4 exact natural-order FP16x2 pairs in 12 PRMTs (0 FP ops!).
// Every E2M1 FP16 value has low byte 0x00; code 8 (-0.0) maps to +0.0 (0x0000).
CUDA_INLINE void decode_mxfp4_natural_8(
    uint32_t q_word, uint32_t &lo0, uint32_t &lo1, uint32_t &hi0, uint32_t &hi1) {
  constexpr uint32_t T0 = 0x3E3C3800u;  // {0.0, 0.5, 1.0, 1.5} high bytes
  constexpr uint32_t T1 = 0x46444240u;  // {2.0, 3.0, 4.0, 6.0} high bytes
  constexpr uint32_t T2 = 0xBEBCB800u;  // {+0.0, -0.5, -1.0, -1.5} high bytes
  constexpr uint32_t T3 = 0xC6C4C2C0u;  // {-2.0, -3.0, -4.0, -6.0} high bytes
  uint32_t h0 = 0u, h1 = 0u;
  byte_lut16x8(q_word, T0, T1, T2, T3, h0, h1);
  const uint32_t lo_h = __byte_perm(h0, h1, 0x6420u);  // [h0, h1, h2, h3]
  const uint32_t hi_h = __byte_perm(h0, h1, 0x7531u);  // [h16, h17, h18, h19]
  lo0 = __byte_perm(0u, lo_h, 0x5040u);
  lo1 = __byte_perm(0u, lo_h, 0x7060u);
  hi0 = __byte_perm(0u, hi_h, 0x5040u);
  hi1 = __byte_perm(0u, hi_h, 0x7060u);
}

// Exact OCP MX float8_e8m0fnu -> FP32 (matches torch.float8_e8m0fnu):
//   e == 0   -> 2^-127 (0x00400000 subnormal)
//   1..254   -> 2^(e - 127) (exact FP32 normal power-of-2)
//   e == 255 -> quiet NaN (0x7fc00000, reserved OCP MX sentinel; also rejected at wire pack boundary).
CUDA_INLINE float e8m0_to_f32(uint32_t e) {
  if (e == 255u) return __uint_as_float(0x7fc00000u);
  return __uint_as_float(e > 0u ? (e << 23) : 0x00400000u);
}

// Single-rounded exact FP32 -> BF16x2 decode for 4 IQ4_NL/IQ4_XS nibbles (zero double-rounding).
// Signed int8 kvalues_iq4nl: {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}.
CUDA_INLINE void decode_iq4_half_bf16(
    uint32_t q_word, uint32_t is_hi, float ds, uint32_t &out0, uint32_t &out1) {
  constexpr uint32_t K0 = 0xBFAD9881u;  // {-127, -104, -83, -65}
  constexpr uint32_t K1 = 0xF6EADDCFu;  // { -49,  -35, -22, -10}
  constexpr uint32_t K2 = 0x26190D01u;  // {   1,   13,  25,  38}
  constexpr uint32_t K3 = 0x71594535u;  // {  53,   69,  89, 113}
  const uint32_t t = (q_word >> (4u * is_hi)) & 0x0F0F0F0Fu;
  const uint32_t t2 = t | (t >> 4);
  const uint32_t nib4 = __byte_perm(t2, 0u, 0x4420u);
  const uint32_t mux = 0x3210u | ((nib4 & 0x8888u) >> 1);
  const uint32_t s4 = __byte_perm(__byte_perm(K0, K1, nib4), __byte_perm(K2, K3, nib4), mux);
  out0 = f32x2_to_bf16x2_u32(
      ds * static_cast<float>(static_cast<int8_t>(s4)),
      ds * static_cast<float>(static_cast<int8_t>(s4 >> 8)));
  out1 = f32x2_to_bf16x2_u32(
      ds * static_cast<float>(static_cast<int8_t>(s4 >> 16)),
      ds * static_cast<float>(static_cast<int8_t>(s4 >> 24)));
}

// Fast exact direct-BF16 decode for 4 MXFP4 E2M1 nibbles + direct BF16 e8m0 scale (zero F2F/FMUL/F2FP!).
// Bit identity: both e==0 (0x0040) and e==255 (0x7FC0) satisfy ((e + 1) & 0xFE) == 0 and equal (e << 7) | 0x0040!
CUDA_INLINE uint32_t e8m0_to_bf16x2(uint32_t e) {
  const uint32_t b = (e << 7) | ((((e + 1u) & 0xFEu) == 0u) ? 0x0040u : 0u);
  return b | (b << 16);
}

CUDA_INLINE void decode_mxfp4_half_bf16(
    uint32_t q_word, uint32_t is_hi, uint32_t sc_bf2, uint32_t &out0, uint32_t &out1) {
  // E2M1 positive BF16 hi/lo bytes (code 0 & code 8 -> +0.0, matching gguf):
  //   pos hi: {0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40}
  //   mag lo: {0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0}
  constexpr uint32_t H0 = 0x3F3F3F00u, H1 = 0x40404040u;
  constexpr uint32_t L0 = 0xC0800000u, L1 = 0xC0804000u;
  const uint32_t t = (q_word >> (4u * is_hi)) & 0x0F0F0F0Fu;
  const uint32_t nib4 = __byte_perm(t | (t >> 4), 0u, 0x4420u);
  const uint32_t mag = nib4 & 0x7777u;
  const uint32_t hb0 = __byte_perm(H0, H1, mag);
  // Apply sign bit only to non-zero bytes (hb0 in {0x00,0x3F,0x40} -> (hb0+0x7F)&0x80 == 0x80 iff non-zero, 0 carry).
  const uint32_t hb = hb0 | ((t << 4) & (hb0 + 0x7F7F7F7Fu) & 0x80808080u);
  const uint32_t lb = __byte_perm(L0, L1, mag);
  const uint32_t v0 = __byte_perm(lb, hb, 0x5140u);
  const uint32_t v1 = __byte_perm(lb, hb, 0x7362u);
  out0 = bf16x2_mul(v0, sc_bf2);
  out1 = bf16x2_mul(v1, sc_bf2);
}

}  // namespace iq4_detail

// =================================================================================================
// 1. TraitIQ4NL (144 B / 256w = 4.5000 bpw — Unit 0 = 8xFP16 d[0..7], Units 1..8 = qs[0..7])
// =================================================================================================

struct TraitIQ4NL : FormatTraitBase {
  static constexpr uint32_t kWords = 36u, kUnits = 9u, kTail = 0u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  struct HdrM0 {
    uint32_t d_pair0, d_pair1;  // lane q holds {d[2q], d[2q+1]} as half2
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    return {
        ld_nc_na_u32(chunk_ptr + 4u * r0 + lane),
        ld_nc_na_u32(chunk_ptr + 4u * (r0 + 8u) + lane),
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t base_lane = g << 2;
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint32_t *up = chunk_ptr + (1u + G) * 512u;
      const uint32_t q0 = ld_nc_na_u32(up + 4u * r0 + lane);
      const uint32_t q1 = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
      uint32_t lo0_a, lo1_a, hi0_a, hi1_a;
      uint32_t lo0_b, lo1_b, hi0_b, hi1_b;
      iq4_detail::decode_iq4_natural_8(q0, lo0_a, lo1_a, hi0_a, hi1_a);
      iq4_detail::decode_iq4_natural_8(q1, lo0_b, lo1_b, hi0_b, hi1_b);
      float pg[kMT][4] = {};
      const uint32_t a_lo[4] = {lo0_a, lo0_b, lo1_a, lo1_b};
      const uint32_t a_hi[4] = {hi0_a, hi0_b, hi1_a, hi1_b};
      mma(a_lo, 2u * G + 0u, pg);
      mma(a_hi, 2u * G + 1u, pg);
      const uint32_t dp0 = __shfl_sync(0xffffffffu, hdr.d_pair0, base_lane | (G >> 1));
      const uint32_t dp1 = __shfl_sync(0xffffffffu, hdr.d_pair1, base_lane | (G >> 1));
      const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>((G & 1u) ? (dp0 >> 16) : (dp0 & 0xFFFFu))));
      const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>((G & 1u) ? (dp1 >> 16) : (dp1 & 0xFFFFu))));
      fold_scale_m0<kMT>(d0, d1, q, live, s_pow2, pg, y_acc);
    }
  }

  static constexpr bool kHasPrefillBf16 = true;
  using PrefillHdr = HdrM0;
  struct PrefillQtr {
    uint32_t q0[2], q1[2];
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    return hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t g0 = 2u * qk;
    return {{ld_nc_na_u32(chunk_ptr + (1u + g0) * 512u + 4u * r0 + lane),
             ld_nc_na_u32(chunk_ptr + (2u + g0) * 512u + 4u * r0 + lane)},
            {ld_nc_na_u32(chunk_ptr + (1u + g0) * 512u + 4u * (r0 + 8u) + lane),
             ld_nc_na_u32(chunk_ptr + (2u + g0) * 512u + 4u * (r0 + 8u) + lane)}};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t lane,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t base_lane = lane & ~3u;
    const uint32_t g_sub = ks_in >> 1, is_hi = ks_in & 1u;
    const uint32_t G = 2u * qk + g_sub;
    const uint32_t dp0 = __shfl_sync(0xffffffffu, hdr.d_pair0, base_lane | (G >> 1));
    const uint32_t dp1 = __shfl_sync(0xffffffffu, hdr.d_pair1, base_lane | (G >> 1));
    const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>((G & 1u) ? (dp0 >> 16) : (dp0 & 0xFFFFu))));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>((G & 1u) ? (dp1 >> 16) : (dp1 & 0xFFFFu))));
    iq4_detail::decode_iq4_half_bf16(qtr.q0[g_sub], is_hi, d0, a[0], a[2]);
    iq4_detail::decode_iq4_half_bf16(qtr.q1[g_sub], is_hi, d1, a[1], a[3]);
  }

  struct HdrM2 {
    uint4 dv;
    uint4 q[8];
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    HdrM2 h;
    h.dv = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr) + rl);
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      h.q[G] = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + (1u + G) * 512u) + rl);
    }
    return h;
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *, uint32_t,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const uint32_t dp[4] = {hdr.dv.x, hdr.dv.y, hdr.dv.z, hdr.dv.w};
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint4 qv = hdr.q[G];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      float pg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      PRAGMA_UNROLL
      for (uint32_t wi = 0u; wi < 4u; wi++) {
        uint32_t lo0, lo1, hi0, hi1;
        iq4_detail::decode_iq4_natural_8(qw[wi], lo0, lo1, hi0, hi1);
        mma(lo0, lo1, 8u * G + wi, pg);
        mma(hi0, hi1, 8u * G + 4u + wi, pg);
      }
      const uint32_t dpair = dp[G >> 1];
      const float d = __half2float(__ushort_as_half(static_cast<unsigned short>((G & 1u) ? (dpair >> 16) : (dpair & 0xFFFFu))));
      fold_scale_m2(d, live, s_pow2, pg, y_acc);
    }
  }
};

// =================================================================================================
// 2. TraitIQ4XS (136 B / 256w = 4.2500 bpw — Units 0..7 = qs[128B], Tail 32 = d|scales_h, Tail 33 = scales_l)
// CRITICAL: |ls * kvalues| <= 32 * 127 = 4064 > 2048 -> fold signed 6-bit ls in [-32, 31] on FP32 pg!
// =================================================================================================

struct TraitIQ4XS : FormatTraitBase {
  static constexpr uint32_t kWords = 34u, kUnits = 8u, kTail = 2u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  struct HdrM0 {
    uint32_t t0_a, t1_a, t0_b, t1_b;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {
        ld_nc_na_u32(chunk_ptr + 32u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 33u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 32u * 128u + r0 + g + 8u),
        ld_nc_na_u32(chunk_ptr + 33u * 128u + r0 + g + 8u),
    };
  }

  CUDA_INLINE static float extract_ls(uint32_t t0, uint32_t t1, uint32_t G) {
    const uint32_t lo4 = (t1 >> (4u * G)) & 0xFu;
    const uint32_t hi2 = (t0 >> (16u + 2u * G)) & 3u;
    return static_cast<float>(static_cast<int32_t>(lo4 | (hi2 << 4)) - 32);
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t q = lane & 3u;
    float p_chunk[kMT][4] = {};
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint32_t *up = chunk_ptr + G * 512u;
      const uint32_t q0 = ld_nc_na_u32(up + 4u * r0 + lane);
      const uint32_t q1 = ld_nc_na_u32(up + 4u * (r0 + 8u) + lane);
      uint32_t lo0_a, lo1_a, hi0_a, hi1_a;
      uint32_t lo0_b, lo1_b, hi0_b, hi1_b;
      iq4_detail::decode_iq4_natural_8(q0, lo0_a, lo1_a, hi0_a, hi1_a);
      iq4_detail::decode_iq4_natural_8(q1, lo0_b, lo1_b, hi0_b, hi1_b);
      float pg[kMT][4] = {};
      const uint32_t a_lo[4] = {lo0_a, lo0_b, lo1_a, lo1_b};
      const uint32_t a_hi[4] = {hi0_a, hi0_b, hi1_a, hi1_b};
      mma(a_lo, 2u * G + 0u, pg);
      mma(a_hi, 2u * G + 1u, pg);
      const float ls0 = extract_ls(hdr.t0_a, hdr.t1_a, G);
      const float ls1 = extract_ls(hdr.t0_b, hdr.t1_b, G);
      fma_scale_m0<kMT>(ls0, ls1, pg, p_chunk);
    }
    const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.t0_a & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.t0_b & 0xFFFFu)));
    fold_scale_m0<kMT>(d0, d1, q, live, s_pow2, p_chunk, y_acc);
  }

  static constexpr bool kHasPrefillBf16 = true;
  using PrefillHdr = HdrM0;
  struct PrefillQtr {
    uint32_t q0[2], q1[2];
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    return hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t g0 = 2u * qk;
    return {{ld_nc_na_u32(chunk_ptr + (g0 + 0u) * 512u + 4u * r0 + lane),
             ld_nc_na_u32(chunk_ptr + (g0 + 1u) * 512u + 4u * r0 + lane)},
            {ld_nc_na_u32(chunk_ptr + (g0 + 0u) * 512u + 4u * (r0 + 8u) + lane),
             ld_nc_na_u32(chunk_ptr + (g0 + 1u) * 512u + 4u * (r0 + 8u) + lane)}};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g_sub = ks_in >> 1, is_hi = ks_in & 1u;
    const uint32_t G = 2u * qk + g_sub;
    const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.t0_a & 0xFFFFu)));
    const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.t0_b & 0xFFFFu)));
    const float ds0 = d0 * extract_ls(hdr.t0_a, hdr.t1_a, G);
    const float ds1 = d1 * extract_ls(hdr.t0_b, hdr.t1_b, G);
    iq4_detail::decode_iq4_half_bf16(qtr.q0[g_sub], is_hi, ds0, a[0], a[2]);
    iq4_detail::decode_iq4_half_bf16(qtr.q1[g_sub], is_hi, ds1, a[1], a[3]);
  }

  struct HdrM2 {
    uint32_t t0, t1;
    uint4 q[8];
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    HdrM2 h;
    h.t0 = ld_nc_na_u32(chunk_ptr + 32u * 128u + rl);
    h.t1 = ld_nc_na_u32(chunk_ptr + 33u * 128u + rl);
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      h.q[G] = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + G * 512u) + rl);
    }
    return h;
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *, uint32_t,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const uint32_t t0 = hdr.t0;
    const uint32_t t1 = hdr.t1;
    float p_chunk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint4 qv = hdr.q[G];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      float pg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      PRAGMA_UNROLL
      for (uint32_t wi = 0u; wi < 4u; wi++) {
        uint32_t lo0, lo1, hi0, hi1;
        iq4_detail::decode_iq4_natural_8(qw[wi], lo0, lo1, hi0, hi1);
        mma(lo0, lo1, 8u * G + wi, pg);
        mma(hi0, hi1, 8u * G + 4u + wi, pg);
      }
      const float ls = extract_ls(t0, t1, G);
      p_chunk[0] = fmaf(ls, pg[0], p_chunk[0]);
      if (live > 1u) p_chunk[1] = fmaf(ls, pg[1], p_chunk[1]);
    }
    const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(t0 & 0xFFFFu)));
    fold_scale_m2(d, live, s_pow2, p_chunk, y_acc);
  }
};

// =================================================================================================
// 3. TraitMXFP4 (136 B / 256w = 4.2500 bpw — Units 0..7 = qs[128B], Tail 32..33 = 8xE8M0 bytes)
// Exact E2M1 FP16 decode in 12 PRMTs / 0 FP ops; per-32 E8M0 scale folded on FP32 pg!
// =================================================================================================

struct TraitMXFP4 : FormatTraitBase {
  static constexpr uint32_t kWords = 34u, kUnits = 8u, kTail = 2u;
  static constexpr bool kHasDscale = false;
  static constexpr KOrder kActKOrder = KOrder::kNatural;
  static constexpr uint32_t kMinGroups = 0u;

  struct HdrM0 {
    uint32_t e0_lo, e0_hi, e1_lo, e1_hi;
  };

  CUDA_INLINE static HdrM0 hoist_hdr_m0(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane) {
    const uint32_t g = lane >> 2;
    return {
        ld_nc_na_u32(chunk_ptr + 32u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 33u * 128u + r0 + g),
        ld_nc_na_u32(chunk_ptr + 32u * 128u + r0 + g + 8u),
        ld_nc_na_u32(chunk_ptr + 33u * 128u + r0 + g + 8u),
    };
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM0>
  CUDA_INLINE static void accumulate_m0(
      const uint32_t *chunk_ptr, const half *, const uint8_t *, uint32_t,
      uint32_t r0, uint32_t lane, uint32_t live,
      const HdrM0 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM0 &&mma, float (&y_acc)[kT / 8u][4]) {
    constexpr uint32_t kMT = kT / 8u;
    const uint32_t q = lane & 3u;
    // Prefetch 1 group ahead in register pipeline to overlap HBM LDG with E2M1 PRMT + HMMA!
    uint32_t nq0 = ld_nc_na_u32(chunk_ptr + 4u * r0 + lane);
    uint32_t nq1 = ld_nc_na_u32(chunk_ptr + 4u * (r0 + 8u) + lane);
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint32_t q0 = nq0, q1 = nq1;
      if (G + 1u < 8u) {
        const uint32_t *nup = chunk_ptr + (G + 1u) * 512u;
        nq0 = ld_nc_na_u32(nup + 4u * r0 + lane);
        nq1 = ld_nc_na_u32(nup + 4u * (r0 + 8u) + lane);
      }
      uint32_t lo0_a, lo1_a, hi0_a, hi1_a;
      uint32_t lo0_b, lo1_b, hi0_b, hi1_b;
      iq4_detail::decode_mxfp4_natural_8(q0, lo0_a, lo1_a, hi0_a, hi1_a);
      iq4_detail::decode_mxfp4_natural_8(q1, lo0_b, lo1_b, hi0_b, hi1_b);
      float pg[kMT][4] = {};
      const uint32_t a_lo[4] = {lo0_a, lo0_b, lo1_a, lo1_b};
      const uint32_t a_hi[4] = {hi0_a, hi0_b, hi1_a, hi1_b};
      mma(a_lo, 2u * G + 0u, pg);
      mma(a_hi, 2u * G + 1u, pg);
      const uint32_t ew0 = (G < 4u) ? hdr.e0_lo : hdr.e0_hi;
      const uint32_t ew1 = (G < 4u) ? hdr.e1_lo : hdr.e1_hi;
      const float sc0 = iq4_detail::e8m0_to_f32((ew0 >> (8u * (G & 3u))) & 0xFFu);
      const float sc1 = iq4_detail::e8m0_to_f32((ew1 >> (8u * (G & 3u))) & 0xFFu);
      fold_scale_m0<kMT>(sc0, sc1, q, live, s_pow2, pg, y_acc);
    }
  }

  static constexpr bool kHasPrefillBf16 = true;
  using PrefillHdr = HdrM0;
  struct PrefillQtr {
    uint32_t q0[2], q1[2];
  };
  CUDA_INLINE static PrefillHdr hoist_prefill_hdr(
      const uint32_t *chunk_ptr, const half *d_ptr, uint32_t r0, uint32_t lane) {
    return hoist_hdr_m0(chunk_ptr, d_ptr, r0, lane);
  }
  CUDA_INLINE static PrefillQtr load_prefill_qtr(
      const uint32_t *chunk_ptr, const half *, uint32_t r0, uint32_t lane,
      const PrefillHdr &, uint32_t qk) {
    const uint32_t g0 = 2u * qk;
    return {{ld_nc_na_u32(chunk_ptr + (g0 + 0u) * 512u + 4u * r0 + lane),
             ld_nc_na_u32(chunk_ptr + (g0 + 1u) * 512u + 4u * r0 + lane)},
            {ld_nc_na_u32(chunk_ptr + (g0 + 0u) * 512u + 4u * (r0 + 8u) + lane),
             ld_nc_na_u32(chunk_ptr + (g0 + 1u) * 512u + 4u * (r0 + 8u) + lane)}};
  }
  template <uint32_t kCopies>
  CUDA_INLINE static void decode_k16_bf16(
      const PrefillQtr &qtr, const uint8_t *, uint32_t, uint32_t,
      const PrefillHdr &hdr, uint32_t qk, uint32_t ks_in, uint32_t (&a)[4]) {
    const uint32_t g_sub = ks_in >> 1, is_hi = ks_in & 1u;
    const uint32_t G = 2u * qk + g_sub;
    const uint32_t ew0 = (G < 4u) ? hdr.e0_lo : hdr.e0_hi;
    const uint32_t ew1 = (G < 4u) ? hdr.e1_lo : hdr.e1_hi;
    const uint32_t sc0 = iq4_detail::e8m0_to_bf16x2((ew0 >> (8u * (G & 3u))) & 0xFFu);
    const uint32_t sc1 = iq4_detail::e8m0_to_bf16x2((ew1 >> (8u * (G & 3u))) & 0xFFu);
    iq4_detail::decode_mxfp4_half_bf16(qtr.q0[g_sub], is_hi, sc0, a[0], a[2]);
    iq4_detail::decode_mxfp4_half_bf16(qtr.q1[g_sub], is_hi, sc1, a[1], a[3]);
  }

  struct HdrM2 {
    uint32_t e_lo, e_hi;
    uint4 q[8];
  };

  CUDA_INLINE static HdrM2 hoist_hdr_m2(
      const uint32_t *chunk_ptr, const half *, uint32_t rl, uint32_t) {
    HdrM2 h;
    h.e_lo = ld_nc_na_u32(chunk_ptr + 32u * 128u + rl);
    h.e_hi = ld_nc_na_u32(chunk_ptr + 33u * 128u + rl);
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      h.q[G] = ld_nc_na_v4(reinterpret_cast<const uint4 *>(chunk_ptr + G * 512u) + rl);
    }
    return h;
  }

  template <uint32_t kCopies, uint32_t kT, class MmaM2>
  CUDA_INLINE static void accumulate_m2(
      const uint32_t *, const half *, const uint8_t *, uint32_t,
      uint32_t, uint32_t, uint32_t live,
      const HdrM2 &hdr,
      const float (*)[1u], const float *s_pow2,
      MmaM2 &&mma, float (&y_acc)[4]) {
    const uint32_t e_lo = hdr.e_lo;
    const uint32_t e_hi = hdr.e_hi;
    PRAGMA_UNROLL
    for (uint32_t G = 0u; G < 8u; G++) {
      const uint4 qv = hdr.q[G];
      const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      float pg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      PRAGMA_UNROLL
      for (uint32_t wi = 0u; wi < 4u; wi++) {
        uint32_t lo0, lo1, hi0, hi1;
        iq4_detail::decode_mxfp4_natural_8(qw[wi], lo0, lo1, hi0, hi1);
        mma(lo0, lo1, 8u * G + wi, pg);
        mma(hi0, hi1, 8u * G + 4u + wi, pg);
      }
      const uint32_t ew = (G < 4u) ? e_lo : e_hi;
      const float sc = iq4_detail::e8m0_to_f32((ew >> (8u * (G & 3u))) & 0xFFu);
      fold_scale_m2(sc, live, s_pow2, pg, y_acc);
    }
  }
};

}  // namespace sm120_unified
